// The paged KV cache — the allocator, block tables, sharing, prefix caching,
// paged attention, and the model's passes through it.
//
// What this suite proves (design/spec-decoding-and-paged-kv.md §4.2):
//
//   * BlockAllocator: FIFO order, refcounts, acquire() from the middle of
//     the free list, every misuse rejected, and a long random run against a
//     naive allocator (a refcount array and a std::deque).
//   * PagedKVCache: the five invariants of paged_kv_cache.h after every
//     operation of fixed-seed random runs of create / create_with_prefix /
//     fork / append / truncate / commit / erase, against a naive model in
//     which a sequence is its token list. Every key and value the runs write
//     is a function of the token prefix it belongs to (fake_kv), as a real
//     model's are, so whatever way a position reached a sequence — computed,
//     forked, or matched in the prefix cache — what gather() must read back
//     is known from the tokens alone. A failed append() must change nothing.
//   * Copy-on-write: a write after fork() never reaches the other sequence,
//     and the shared last block is copied once, by the first writer only.
//   * Prefix caching: a hit reuses the very blocks, matched token for token;
//     under a hash for which every block collides, the random runs behave
//     exactly as under the real hash; at least one token is always left to
//     compute; released blocks are revived until evicted.
//   * paged_attention: bit for bit ops::attention on gather()'s copy (they
//     share one kernel, attention_kernel.h), within tol::kAttention of
//     ref::attention, and thread-invariant, for block sizes that do and do
//     not divide the length, over shuffled block tables and over tables
//     that are contiguous, partly contiguous and permuted in the pool; and
//     at 2048 keys, where rows are split along their keys and the splits
//     spread over the threads, with block sizes that do and do not divide a
//     split. The key source under it (PagedKeys, paged_keys.h) hands the
//     kernel one run per stretch of blocks consecutive in the pool: checked
//     against the maximal runs for every key range of such tables.
//   * Model::forward / forward_all through the cache: the logits and hidden
//     states of the same passes on the model's own cache, BIT FOR BIT, for
//     block sizes 1, 7 and 16, prefill, decode, rewinds, two forks that
//     diverge after a shared prompt, and prefix-cache hits; every argument
//     check, before anything is written; and a pass that throws midway
//     leaves the sequence at start_pos, with nothing half-written cached.
//     On SmolLM2: the oracle's 64 greedy ids, and the same logits as the
//     model's own cache at every step.
//   * The stats: fragmentation and sharing figures for hand-computed cases,
//     and recomputed from the block tables after every random step.
//   * Property sweeps, block sizes 1, 3, 7, 127, 128, 129 and 200 against
//     GQA groups 1 to 12: paged_attention bit for bit ops::attention over
//     tangled tables (scrambled free list, interleaved sequences, rewinds,
//     forks) at start positions inside a block; and the tiny model's random
//     pass runs (decode, verification passes, rewinds, chunks; a fork
//     partway; prefix caching in half) bit for bit the own cache's.
//
// Bit for bit is a promise of this implementation, not of the header (which
// allows paged_attention to reassociate within tol::kAttention): it holds
// because a paged pass differs from a contiguous one only in where values are
// loaded and stored, never in what is added in which order. The tests hold
// it to that, so a change that breaks it is noticed.
//
// The SmolLM2 cases run on two kernel threads (every threaded op is bitwise
// thread-invariant, and two keep the suite light on a shared machine). Under
// a sanitizer they run one prompt and fewer tokens.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../src/attention/paged_keys.h"
#include "../../src/attention/paged_kv_cache_detail.h"
#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/thread_invariant.h"
#include "common/tiny_model.h"
#include "common/tolerances.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/ops.h"
#include "minillm/paged_kv_cache.h"
#include "minillm/runtime.h"

// Sanitizers: GCC defines the macros, Clang has the feature tests.
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define MINILLM_TEST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define MINILLM_TEST_SANITIZED 1
#endif
#endif
#ifndef MINILLM_TEST_SANITIZED
#define MINILLM_TEST_SANITIZED 0
#endif

using namespace minillm;
using namespace minillm::test;
namespace fs = std::filesystem;

namespace {

constexpr bool kSanitized = MINILLM_TEST_SANITIZED;

/// The what() of the E that f() throws. Fails the enclosing test if f returns,
/// or throws anything else.
template <class E, class F>
std::string thrown(F&& f) {
  try {
    f();
  } catch (const E& e) {
    return e.what();
  } catch (const std::exception& e) {
    FAIL_CHECK("threw the wrong exception type: " << e.what());
    return {};
  }
  FAIL_CHECK("returned without throwing");
  return {};
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

std::string exact(float v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.9g", static_cast<double>(v));
  return buf;
}

/// Fails, naming the first differing element, unless `actual` and `expected`
/// are the same floats bit for bit.
void check_bitwise(std::span<const float> actual, std::span<const float> expected,
                   const std::string& label) {
  if (actual.size() != expected.size()) {
    FAIL_CHECK(label << ": " << actual.size() << " values, expected " << expected.size());
    return;
  }
  std::int64_t differ = 0;
  std::int64_t first = -1;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
      if (first < 0) first = static_cast<std::int64_t>(i);
      ++differ;
    }
  }
  if (first >= 0) {
    const auto i = static_cast<std::size_t>(first);
    FAIL_CHECK(label << ": " << differ << " of " << actual.size()
                     << " values differ in their bits; first at index " << first << ": "
                     << exact(actual[i]) << " vs " << exact(expected[i]));
  }
}

std::vector<float> copy_of(std::span<const float> s) { return {s.begin(), s.end()}; }

std::vector<std::int32_t> copy_of(std::span<const std::int32_t> s) { return {s.begin(), s.end()}; }

std::vector<std::int32_t> concat(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
  std::vector<std::int32_t> out(a.begin(), a.end());
  out.insert(out.end(), b.begin(), b.end());
  return out;
}

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

/// Restores the kernel thread count when it goes out of scope.
struct ThreadCount {
  explicit ThreadCount(int n) : saved(num_threads()) { set_num_threads(n); }
  ~ThreadCount() { set_num_threads(saved); }
  ThreadCount(const ThreadCount&) = delete;
  ThreadCount& operator=(const ThreadCount&) = delete;
  int saved;
};

/// Swaps the prefix cache's hash for caches constructed in its scope.
struct HashOverride {
  explicit HashOverride(paged_detail::BlockHashFn fn)
      : saved(paged_detail::set_block_hash_for_testing(fn)) {}
  ~HashOverride() { paged_detail::set_block_hash_for_testing(saved); }
  HashOverride(const HashOverride&) = delete;
  HashOverride& operator=(const HashOverride&) = delete;
  paged_detail::BlockHashFn saved;
};

/// Every block collides: the index degenerates to one bucket.
std::uint64_t colliding_hash(std::uint64_t, std::span<const std::int32_t>) { return 42; }

// ---------------------------------------------------------------------------
// Fake keys and values: a function of the token prefix alone
// ---------------------------------------------------------------------------

std::uint64_t mix(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

/// The hash of tokens [0, p] from that of [0, p - 1].
std::uint64_t extend(std::uint64_t prefix, std::int32_t token) {
  return mix(prefix * 31 + static_cast<std::uint32_t>(token) + 1);
}

/// Element e of the key (kv = 0) or value (kv = 1) of the position whose
/// token prefix hashes to `prefix`, in `layer`: a float in [0, 1), exact.
float fake_kv(std::uint64_t prefix, std::int64_t layer, int kv, std::int64_t e) {
  const std::uint64_t h =
      mix(prefix ^ mix(static_cast<std::uint64_t>(layer * 2 + kv) * 1000003 +
                       static_cast<std::uint64_t>(e)));
  return static_cast<float>(h >> 40) / static_cast<float>(1 << 24);
}

/// What a pass does after append(): writes fake_kv for positions
/// [start, length(seq)) of every layer, through k_slot / v_slot.
void write_fake(PagedKVCache& cache, SeqId seq, std::int64_t start) {
  const std::vector<std::int32_t> toks = copy_of(cache.tokens(seq));
  const std::int64_t slot = cache.n_kv_heads() * cache.head_dim();
  std::uint64_t h = 0;
  for (std::int64_t pos = 0; pos < static_cast<std::int64_t>(toks.size()); ++pos) {
    h = extend(h, toks[static_cast<std::size_t>(pos)]);
    if (pos < start) continue;
    for (std::int64_t l = 0; l < cache.n_layers(); ++l) {
      float* k = cache.k_slot(seq, l, pos);
      float* v = cache.v_slot(seq, l, pos);
      for (std::int64_t e = 0; e < slot; ++e) {
        k[e] = fake_kv(h, l, 0, e);
        v[e] = fake_kv(h, l, 1, e);
      }
    }
  }
}

/// "" if gather() reads fake_kv of the sequence's tokens in every layer;
/// otherwise where it does not.
std::string contents_error(const PagedKVCache& cache, SeqId seq) {
  const std::vector<std::int32_t> toks = copy_of(cache.tokens(seq));
  const auto len = static_cast<std::int64_t>(toks.size());
  const std::int64_t slot = cache.n_kv_heads() * cache.head_dim();
  for (std::int64_t l = 0; l < cache.n_layers(); ++l) {
    Tensor k = Tensor::empty(Shape{len, cache.n_kv_heads(), cache.head_dim()});
    Tensor v = Tensor::empty(Shape{len, cache.n_kv_heads(), cache.head_dim()});
    cache.gather(seq, l, k, v);
    std::uint64_t h = 0;
    for (std::int64_t pos = 0; pos < len; ++pos) {
      h = extend(h, toks[static_cast<std::size_t>(pos)]);
      for (std::int64_t e = 0; e < slot; ++e) {
        if (k.f32()[pos * slot + e] != fake_kv(h, l, 0, e) ||
            v.f32()[pos * slot + e] != fake_kv(h, l, 1, e)) {
          return "sequence " + std::to_string(seq) + " layer " + std::to_string(l) +
                 " position " + std::to_string(pos) + " element " + std::to_string(e) +
                 " does not hold its tokens' keys and values";
        }
      }
    }
  }
  return {};
}

/// The full state a failed call must leave alone.
struct Snapshot {
  std::map<SeqId, std::pair<std::vector<std::int32_t>, std::vector<BlockId>>> seqs;
  std::vector<std::int32_t> refcounts;
  std::int64_t free_blocks = 0;
  std::int64_t cow_copies = 0;
  std::int64_t prefix_hit_tokens = 0;

  static Snapshot of(const PagedKVCache& cache, const std::vector<SeqId>& live) {
    Snapshot s;
    for (const SeqId id : live) {
      s.seqs[id] = {copy_of(cache.tokens(id)),
                    std::vector<BlockId>(cache.block_table(id).begin(),
                                         cache.block_table(id).end())};
    }
    for (BlockId b = 0; b < cache.n_blocks(); ++b) {
      s.refcounts.push_back(cache.allocator().refcount(b));
    }
    const PagedKVCacheStats st = cache.stats();
    s.free_blocks = st.free_blocks;
    s.cow_copies = st.cow_copies;
    s.prefix_hit_tokens = st.prefix_hit_tokens;
    return s;
  }

  bool operator==(const Snapshot&) const = default;
};

/// The five invariants, and every stats() figure recomputed from the block
/// tables, against `expected` (each live sequence's tokens). "" if all hold.
std::string invariant_error(const PagedKVCache& cache,
                            const std::map<SeqId, std::vector<std::int32_t>>& expected) {
  const std::int64_t bs = cache.block_size();
  const std::int64_t n = cache.n_blocks();
  std::vector<std::int32_t> refs(static_cast<std::size_t>(n), 0);
  std::vector<std::int64_t> valid(static_cast<std::size_t>(n), 0);
  std::int64_t logical = 0;
  for (const auto& [seq, toks] : expected) {
    const std::string name = "sequence " + std::to_string(seq);
    if (!cache.contains(seq)) return name + " is not live";
    const auto len = static_cast<std::int64_t>(toks.size());
    if (cache.length(seq) != len) {
      return name + " has length " + std::to_string(cache.length(seq)) + ", expected " +
             std::to_string(len);
    }
    if (copy_of(cache.tokens(seq)) != toks) return name + " holds the wrong tokens";
    const std::span<const BlockId> table = cache.block_table(seq);
    // 1. ceil(length / block_size) blocks.
    if (static_cast<std::int64_t>(table.size()) != ceil_div(len, bs)) {
      return name + " has " + std::to_string(table.size()) + " blocks for " +
             std::to_string(len) + " positions";
    }
    for (std::size_t i = 0; i < table.size(); ++i) {
      const BlockId b = table[i];
      if (b < 0 || b >= n) return name + " names block " + std::to_string(b);
      ++refs[static_cast<std::size_t>(b)];
      valid[static_cast<std::size_t>(b)] =
          std::max(valid[static_cast<std::size_t>(b)],
                   std::min(bs, len - static_cast<std::int64_t>(i) * bs));
    }
    logical += len;
    // 4 and 5: whatever path its positions took, the sequence reads the
    // keys and values of its own token prefix.
    const std::string contents = contents_error(cache, seq);
    if (!contents.empty()) return contents;
  }
  // 2. refcount = table entries naming the block; free exactly when 0.
  std::int64_t free = 0, shared = 0, slots_used = 0;
  for (BlockId b = 0; b < n; ++b) {
    const std::int32_t r = refs[static_cast<std::size_t>(b)];
    if (cache.allocator().refcount(b) != r) {
      return "block " + std::to_string(b) + " has refcount " +
             std::to_string(cache.allocator().refcount(b)) + " but " + std::to_string(r) +
             " table entries";
    }
    free += r == 0 ? 1 : 0;
    shared += r > 1 ? 1 : 0;
    slots_used += valid[static_cast<std::size_t>(b)];
  }
  const PagedKVCacheStats st = cache.stats();
  const std::size_t block_bytes =
      2 * static_cast<std::size_t>(cache.n_layers() * bs * cache.n_kv_heads() * cache.head_dim()) *
      sizeof(float);
  if (cache.free_blocks() != free || st.free_blocks != free || st.used_blocks != n - free ||
      st.shared_blocks != shared || st.sequences != static_cast<std::int64_t>(expected.size()) ||
      st.logical_tokens != logical || st.slots_used != slots_used ||
      st.slots_allocated != (n - free) * bs || st.cached_blocks < 0 ||
      st.cached_blocks > free || (!cache.prefix_caching() && st.cached_blocks != 0) ||
      st.bytes_per_block != block_bytes ||
      st.bytes_used != static_cast<std::size_t>(n - free) * block_bytes ||
      st.bytes_pool != static_cast<std::size_t>(n) * block_bytes) {
    return "stats() disagree with the block tables";
  }
  return {};
}

}  // namespace

// ===========================================================================
// BlockAllocator
// ===========================================================================

TEST_CASE("BlockAllocator: every block starts free, and allocation is FIFO in id order") {
  BlockAllocator a(4);
  CHECK(a.n_blocks() == 4);
  CHECK(a.free_blocks() == 4);
  CHECK(a.used_blocks() == 0);
  for (BlockId b = 0; b < 4; ++b) CHECK(a.refcount(b) == 0);

  for (BlockId expected = 0; expected < 4; ++expected) {
    CHECK(a.allocate() == expected);
    CHECK(a.refcount(expected) == 1);
  }
  CHECK(a.free_blocks() == 0);
  CHECK(a.used_blocks() == 4);
  CHECK(contains(thrown<std::runtime_error>([&] { a.allocate(); }), "all 4 blocks are in use"));

  // Released blocks queue at the back, in release order.
  CHECK(a.release(2));
  CHECK(a.release(0));
  CHECK(a.free_blocks() == 2);
  CHECK(a.allocate() == 2);
  CHECK(a.allocate() == 0);
}

TEST_CASE("BlockAllocator: references, and release() reports the last one") {
  BlockAllocator a(2);
  const BlockId b = a.allocate();
  a.retain(b);
  a.retain(b);
  CHECK(a.refcount(b) == 3);
  CHECK_FALSE(a.release(b));
  CHECK_FALSE(a.release(b));
  CHECK(a.free_blocks() == 1);
  CHECK(a.release(b));
  CHECK(a.refcount(b) == 0);
  CHECK(a.free_blocks() == 2);
}

TEST_CASE("BlockAllocator: acquire() takes a block from the middle of the free list") {
  BlockAllocator a(5);
  a.acquire(2);
  CHECK(a.refcount(2) == 1);
  CHECK(a.free_blocks() == 4);
  // The rest of the queue keeps its order around the gap.
  CHECK(a.allocate() == 0);
  CHECK(a.allocate() == 1);
  CHECK(a.allocate() == 3);
  // The head and the tail of the queue can be acquired too.
  a.acquire(4);
  CHECK(a.free_blocks() == 0);
  CHECK(a.release(2));
  CHECK(a.release(0));
  CHECK(a.release(4));
  a.acquire(4);  // the tail
  a.acquire(2);  // the head
  CHECK(a.allocate() == 0);
}

TEST_CASE("BlockAllocator: every misuse is rejected, double frees included") {
  CHECK_THROWS_AS(BlockAllocator(0), std::invalid_argument);
  CHECK_THROWS_AS(BlockAllocator(-1), std::invalid_argument);
  CHECK_THROWS_AS(BlockAllocator(std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1),
                  std::invalid_argument);

  BlockAllocator a(3);
  const BlockId b = a.allocate();
  for (const BlockId bad : {-1, 3}) {
    CHECK_THROWS_AS(a.acquire(bad), std::out_of_range);
    CHECK_THROWS_AS(a.retain(bad), std::out_of_range);
    CHECK_THROWS_AS(a.release(bad), std::out_of_range);
    CHECK_THROWS_AS(a.refcount(bad), std::out_of_range);
  }
  CHECK(contains(thrown<std::logic_error>([&] { a.acquire(b); }), "is not free"));
  CHECK(contains(thrown<std::logic_error>([&] { a.retain(1); }), "is free"));
  CHECK(a.release(b));
  CHECK(contains(thrown<std::logic_error>([&] { a.release(b); }), "already free"));
  // Nothing above changed the state.
  CHECK(a.free_blocks() == 3);
  CHECK(a.allocate() == 1);
}

TEST_CASE("BlockAllocator: the empty allocator, and moves") {
  BlockAllocator empty;
  CHECK(empty.n_blocks() == 0);
  CHECK(empty.free_blocks() == 0);
  CHECK_THROWS_AS(empty.allocate(), std::runtime_error);
  CHECK_THROWS_AS(empty.refcount(0), std::out_of_range);

  BlockAllocator a(3);
  a.allocate();
  BlockAllocator b(std::move(a));
  CHECK(b.free_blocks() == 2);
  CHECK(b.allocate() == 1);
  empty = std::move(b);
  CHECK(empty.n_blocks() == 3);
  CHECK(empty.allocate() == 2);
}

TEST_CASE("BlockAllocator: a long random run matches a naive refcount array and deque") {
  for (const std::uint64_t seed : {1u, 2u, 3u}) {
    CAPTURE(seed);
    constexpr std::int64_t kBlocks = 23;
    BlockAllocator a(kBlocks);
    std::vector<std::int32_t> refs(kBlocks, 0);
    std::deque<BlockId> queue;
    for (BlockId b = 0; b < kBlocks; ++b) queue.push_back(b);
    std::mt19937_64 rng(seed);
    for (int step = 0; step < 5000; ++step) {
      const auto b = static_cast<BlockId>(rng() % kBlocks);
      switch (rng() % 4) {
        case 0:  // allocate
          if (queue.empty()) {
            CHECK_THROWS_AS(a.allocate(), std::runtime_error);
          } else {
            REQUIRE(a.allocate() == queue.front());
            refs[static_cast<std::size_t>(queue.front())] = 1;
            queue.pop_front();
          }
          break;
        case 1:  // acquire
          if (refs[static_cast<std::size_t>(b)] != 0) {
            CHECK_THROWS_AS(a.acquire(b), std::logic_error);
          } else {
            a.acquire(b);
            refs[static_cast<std::size_t>(b)] = 1;
            queue.erase(std::find(queue.begin(), queue.end(), b));
          }
          break;
        case 2:  // retain
          if (refs[static_cast<std::size_t>(b)] == 0) {
            CHECK_THROWS_AS(a.retain(b), std::logic_error);
          } else {
            a.retain(b);
            ++refs[static_cast<std::size_t>(b)];
          }
          break;
        default:  // release
          if (refs[static_cast<std::size_t>(b)] == 0) {
            CHECK_THROWS_AS(a.release(b), std::logic_error);
          } else {
            const bool last = --refs[static_cast<std::size_t>(b)] == 0;
            REQUIRE(a.release(b) == last);
            if (last) queue.push_back(b);
          }
          break;
      }
      if (a.free_blocks() != static_cast<std::int64_t>(queue.size())) {
        FAIL("step " << step << ": " << a.free_blocks() << " free blocks, the naive allocator has "
                     << queue.size());
      }
    }
    for (BlockId b = 0; b < kBlocks; ++b) CHECK(a.refcount(b) == refs[static_cast<std::size_t>(b)]);
  }
}

// ===========================================================================
// PagedKVCache: construction, sequences, append / truncate
// ===========================================================================

TEST_CASE("PagedKVCache reports its geometry, and checks it") {
  const PagedKVCache cache(3, 2, 5, 4, 10, true);
  CHECK(cache.n_layers() == 3);
  CHECK(cache.n_kv_heads() == 2);
  CHECK(cache.head_dim() == 5);
  CHECK(cache.block_size() == 4);
  CHECK(cache.n_blocks() == 10);
  CHECK(cache.prefix_caching());
  CHECK(cache.free_blocks() == 10);
  const PagedKVCacheStats st = cache.stats();
  CHECK(st.bytes_per_block == 2u * 3 * 4 * 2 * 5 * sizeof(float));
  CHECK(st.bytes_pool == 10 * st.bytes_per_block);
  CHECK(st.bytes_used == 0);
  CHECK(st.sequences == 0);
  CHECK(cache.k_block(2, 9).shape() == Shape{4, 2, 5});
  CHECK(cache.k_block(2, 9).is_contiguous());

  for (const std::int64_t bad : {0, -1}) {
    CHECK_THROWS_AS(PagedKVCache(bad, 2, 5, 4, 10), std::invalid_argument);
    CHECK_THROWS_AS(PagedKVCache(3, bad, 5, 4, 10), std::invalid_argument);
    CHECK_THROWS_AS(PagedKVCache(3, 2, bad, 4, 10), std::invalid_argument);
    CHECK_THROWS_AS(PagedKVCache(3, 2, 5, bad, 10), std::invalid_argument);
    CHECK_THROWS_AS(PagedKVCache(3, 2, 5, 4, bad), std::invalid_argument);
  }
  CHECK_THROWS_AS(PagedKVCache(1, 1, 1, 1, std::int64_t{1} << 31), std::invalid_argument);
  // Fits int32 blocks, but not int64 elements.
  CHECK(contains(thrown<std::invalid_argument>(
                     [] { PagedKVCache(1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20); }),
                 "does not fit int64"));

  ModelConfig cfg = tiny_config();
  const PagedKVCache from_cfg = PagedKVCache::for_model(cfg, 16, 8);
  CHECK(from_cfg.n_layers() == cfg.num_hidden_layers);
  CHECK(from_cfg.n_kv_heads() == cfg.num_key_value_heads);
  CHECK(from_cfg.head_dim() == cfg.head_dim);
  CHECK_FALSE(from_cfg.prefix_caching());
}

TEST_CASE("an empty PagedKVCache holds sequences of length 0 and no blocks") {
  PagedKVCache cache;
  CHECK(cache.n_blocks() == 0);
  CHECK(cache.free_blocks() == 0);
  const SeqId s = cache.create();
  CHECK(cache.length(s) == 0);
  const std::int32_t tok = 1;
  CHECK_THROWS_AS(cache.append(s, 0, std::span(&tok, 1)), std::runtime_error);
  CHECK(cache.blocks_needed(s, 0, 3) > cache.free_blocks());
  CHECK(cache.blocks_needed(s, 0, std::numeric_limits<std::int64_t>::max()) ==
        std::numeric_limits<std::int64_t>::max());
  cache.truncate(s, 0);
  CHECK_THROWS_AS(cache.k_block(0, 0), std::out_of_range);
  CHECK(cache.stats().bytes_pool == 0);
  cache.erase(s);
}

TEST_CASE("sequences: handles increase, are never reused, and every accessor checks them") {
  PagedKVCache cache(1, 1, 2, 4, 8);
  const SeqId a = cache.create();
  const SeqId b = cache.create();
  CHECK(b > a);
  CHECK(cache.contains(a));
  cache.erase(a);
  CHECK_FALSE(cache.contains(a));
  const SeqId c = cache.create();
  CHECK(c > b);

  const std::int32_t tok = 0;
  Tensor k = Tensor::empty(Shape{0, 1, 2});
  for (const SeqId bad : {a, SeqId{-1}, SeqId{99}}) {
    CHECK_THROWS_AS(cache.length(bad), std::out_of_range);
    CHECK_THROWS_AS(cache.tokens(bad), std::out_of_range);
    CHECK_THROWS_AS(cache.block_table(bad), std::out_of_range);
    CHECK_THROWS_AS(cache.fork(bad), std::out_of_range);
    CHECK_THROWS_AS(cache.erase(bad), std::out_of_range);
    CHECK_THROWS_AS(cache.append(bad, 0, std::span(&tok, 1)), std::out_of_range);
    CHECK_THROWS_AS(cache.blocks_needed(bad, 0, 1), std::out_of_range);
    CHECK_THROWS_AS(cache.commit(bad), std::out_of_range);
    CHECK_THROWS_AS(cache.truncate(bad, 0), std::out_of_range);
    CHECK_THROWS_AS(cache.k_slot(bad, 0, 0), std::out_of_range);
    CHECK_THROWS_AS(cache.v_slot(bad, 0, 0), std::out_of_range);
    CHECK_THROWS_AS(cache.gather(bad, 0, k, k), std::out_of_range);
  }
}

TEST_CASE("append() takes blocks as positions need them, and writes go where tokens say") {
  // block_size 4: positions 0-3 in the first block, 4-7 the second, ...
  PagedKVCache cache(2, 2, 3, 4, 8);
  const SeqId s = cache.create();
  const std::vector<std::int32_t> first = {5, 6, 7};
  CHECK(cache.blocks_needed(s, 0, 3) == 1);
  cache.append(s, 0, first);
  CHECK(cache.length(s) == 3);
  CHECK(copy_of(cache.tokens(s)) == first);
  REQUIRE(cache.block_table(s).size() == 1);
  CHECK(cache.block_table(s)[0] == 0);
  write_fake(cache, s, 0);

  // Five more: fills block 0, takes blocks 1 and 2.
  const std::vector<std::int32_t> more = {8, 9, 10, 11, 12};
  CHECK(cache.blocks_needed(s, 3, 5) == 1);
  cache.append(s, 3, more);
  CHECK(cache.length(s) == 8);
  CHECK(std::vector<BlockId>(cache.block_table(s).begin(), cache.block_table(s).end()) ==
        std::vector<BlockId>{0, 1});
  write_fake(cache, s, 3);
  CHECK(contents_error(cache, s).empty());

  // A slot is [kv_head][head_dim] floats inside its block of its layer.
  CHECK(cache.k_slot(s, 1, 5) == cache.k_block(1, 1).f32() + 1 * 6);
  CHECK(cache.v_slot(s, 0, 2) == cache.v_block(0, 0).f32() + 2 * 6);

  // A pass that rewinds: positions from 6 on are replaced.
  const std::vector<std::int32_t> redo = {1, 2, 3};
  cache.append(s, 6, redo);
  CHECK(copy_of(cache.tokens(s)) == std::vector<std::int32_t>{5, 6, 7, 8, 9, 10, 1, 2, 3});
  CHECK(cache.block_table(s).size() == 3);
  write_fake(cache, s, 6);
  CHECK(contents_error(cache, s).empty());
  CHECK(cache.stats().cow_copies == 0);

  // Argument checks, each before anything changes.
  const Snapshot before = Snapshot::of(cache, {s});
  CHECK_THROWS_AS(cache.append(s, -1, redo), std::out_of_range);
  CHECK_THROWS_AS(cache.append(s, 10, redo), std::out_of_range);
  CHECK_THROWS_AS(cache.append(s, 0, std::span<const std::int32_t>()), std::invalid_argument);
  CHECK_THROWS_AS(cache.blocks_needed(s, 10, 1), std::out_of_range);
  CHECK_THROWS_AS(cache.blocks_needed(s, 0, 0), std::invalid_argument);
  // An n past what start + n can count is rejected, not overflowed; up to
  // there the count is exact (INT64_MAX = 4q + 3 positions take q + 1 blocks).
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  CHECK(contains(thrown<std::invalid_argument>([&] { cache.blocks_needed(s, 9, kMax - 8); }),
                 "does not fit int64"));
  CHECK(cache.blocks_needed(s, 9, kMax - 9) == kMax / 4 + 1 - 3);
  CHECK(cache.blocks_needed(s, 0, kMax) == kMax / 4 + 1);
  CHECK_THROWS_AS(cache.k_slot(s, 2, 0), std::out_of_range);
  CHECK_THROWS_AS(cache.k_slot(s, -1, 0), std::out_of_range);
  CHECK_THROWS_AS(cache.k_slot(s, 0, 9), std::out_of_range);
  CHECK_THROWS_AS(cache.v_slot(s, 0, -1), std::out_of_range);
  CHECK(Snapshot::of(cache, {s}) == before);
}

TEST_CASE("truncate() is the rollback: whole blocks past the new end are released") {
  PagedKVCache cache(1, 1, 2, 4, 4);
  const SeqId s = cache.create();
  const std::vector<std::int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  cache.append(s, 0, toks);
  write_fake(cache, s, 0);
  CHECK(cache.free_blocks() == 1);

  cache.truncate(s, 5);
  CHECK(cache.length(s) == 5);
  CHECK(cache.block_table(s).size() == 2);
  CHECK(cache.free_blocks() == 2);
  CHECK(contents_error(cache, s).empty());
  cache.truncate(s, 5);  // to its own length: nothing
  CHECK(cache.free_blocks() == 2);
  CHECK_THROWS_AS(cache.truncate(s, 6), std::out_of_range);
  CHECK_THROWS_AS(cache.truncate(s, -1), std::out_of_range);

  // Its own block, so the next append writes in place: no copy.
  const std::vector<std::int32_t> next = {42};
  cache.append(s, 5, next);
  write_fake(cache, s, 5);
  CHECK(cache.stats().cow_copies == 0);
  CHECK(contents_error(cache, s).empty());

  cache.truncate(s, 0);
  CHECK(cache.block_table(s).empty());
  CHECK(cache.free_blocks() == 4);
}

TEST_CASE("append() takes a span of the sequence's own tokens, even when it grows past them") {
  // A pass that recomputes positions from the tokens the cache holds: the
  // span points into storage that growing the sequence may reallocate.
  PagedKVCache cache(1, 1, 2, 4, 64);
  const SeqId s = cache.create();
  std::vector<std::int32_t> expected = {1, 2, 3, 4, 5};
  cache.append(s, 0, expected);
  for (int i = 0; i < 8; ++i) {
    const std::int64_t len = cache.length(s);
    const std::vector<std::int32_t> tail(expected.end() - 3, expected.end());
    expected.resize(static_cast<std::size_t>(len - 2));
    expected.insert(expected.end(), tail.begin(), tail.end());
    cache.append(s, len - 2, cache.tokens(s).subspan(static_cast<std::size_t>(len - 3)));
    REQUIRE(copy_of(cache.tokens(s)) == expected);
  }
  write_fake(cache, s, 0);
  CHECK(contents_error(cache, s).empty());
}

TEST_CASE("append() is all or nothing when the pool runs out, and counts what truncation frees") {
  PagedKVCache cache(1, 1, 2, 4, 3);
  const SeqId a = cache.create();
  const SeqId b = cache.create();
  const std::vector<std::int32_t> eight = {1, 2, 3, 4, 5, 6, 7, 8};
  cache.append(a, 0, eight);
  write_fake(cache, a, 0);
  const std::vector<std::int32_t> two = {1, 2};
  cache.append(b, 0, two);
  write_fake(cache, b, 0);
  CHECK(cache.free_blocks() == 0);

  const Snapshot before = Snapshot::of(cache, {a, b});
  const std::vector<std::int32_t> one = {9};
  CHECK(cache.blocks_needed(a, 8, 1) == 1);
  CHECK(contains(thrown<std::runtime_error>([&] { cache.append(a, 8, one); }),
                 "1 block(s) needed"));
  CHECK(Snapshot::of(cache, {a, b}) == before);
  CHECK(contents_error(cache, a).empty());

  // Rewinding a to 3 frees its second block, which the five positions
  // [3, 8) then need: blocks_needed says 1 > 0 free, but the append fits.
  const std::vector<std::int32_t> five = {9, 9, 9, 9, 9};
  CHECK(cache.blocks_needed(a, 3, 5) == 1);
  cache.append(a, 3, five);
  write_fake(cache, a, 3);
  CHECK(cache.length(a) == 8);
  CHECK(contents_error(cache, a).empty());
  CHECK(contents_error(cache, b).empty());
}

// ===========================================================================
// fork() and copy-on-write
// ===========================================================================

TEST_CASE("fork() shares every block and copies nothing; the first writer copies the shared tail") {
  PagedKVCache cache(2, 2, 3, 4, 8);
  const SeqId a = cache.create();
  const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6};  // one full block, one partial
  cache.append(a, 0, prompt);
  write_fake(cache, a, 0);

  const SeqId b = cache.fork(a);
  CHECK(copy_of(cache.tokens(b)) == prompt);
  CHECK(std::equal(cache.block_table(a).begin(), cache.block_table(a).end(),
                   cache.block_table(b).begin(), cache.block_table(b).end()));
  for (const BlockId blk : cache.block_table(a)) CHECK(cache.allocator().refcount(blk) == 2);
  PagedKVCacheStats st = cache.stats();
  CHECK(st.cow_copies == 0);
  CHECK(st.used_blocks == 2);
  CHECK(st.shared_blocks == 2);
  CHECK(st.logical_tokens == 12);
  CHECK(st.slots_used == 6);
  CHECK(st.sharing_factor() == doctest::Approx(2.0));

  // Neither may write a shared block: that would change the other's keys.
  CHECK(contains(thrown<std::logic_error>([&] { cache.k_slot(a, 0, 5); }), "shared (refcount 2)"));
  CHECK_THROWS_AS(cache.v_slot(b, 1, 0), std::logic_error);

  // b writes first: its partial tail block is copied (slots 0 and 1 of it),
  // once; the full block stays shared.
  CHECK(cache.blocks_needed(b, 6, 1) == 1);
  const std::vector<std::int32_t> tail_b = {7};
  cache.append(b, 6, tail_b);
  write_fake(cache, b, 6);
  CHECK(cache.stats().cow_copies == 1);
  CHECK(cache.block_table(a)[0] == cache.block_table(b)[0]);
  CHECK(cache.block_table(a)[1] != cache.block_table(b)[1]);
  CHECK(contents_error(cache, a).empty());
  CHECK(contents_error(cache, b).empty());

  // Then a: its tail block is its own again, so it writes in place.
  CHECK(cache.blocks_needed(a, 6, 1) == 0);
  const std::vector<std::int32_t> tail_a = {8, 9};
  cache.append(a, 6, tail_a);
  write_fake(cache, a, 6);
  CHECK(cache.stats().cow_copies == 1);
  CHECK(contents_error(cache, a).empty());
  CHECK(contents_error(cache, b).empty());

  // A rewind into the shared full block copies it, carrying slots [0, 2).
  // blocks_needed counts the copy and the block for position 4, not the
  // block the rewind releases.
  const std::vector<std::int32_t> redo = {0, 0, 0};
  CHECK(cache.blocks_needed(b, 2, 3) == 2);
  cache.append(b, 2, redo);
  write_fake(cache, b, 2);
  CHECK(cache.stats().cow_copies == 2);
  CHECK(cache.block_table(a)[0] != cache.block_table(b)[0]);
  CHECK(contents_error(cache, a).empty());
  CHECK(contents_error(cache, b).empty());
  CHECK(copy_of(cache.tokens(a)) == std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 8, 9});
  CHECK(copy_of(cache.tokens(b)) == std::vector<std::int32_t>{1, 2, 0, 0, 0});
}

TEST_CASE("a fork at a block boundary needs no copy, and erase drops only one reference") {
  PagedKVCache cache(1, 1, 2, 4, 8);
  const SeqId a = cache.create();
  const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
  cache.append(a, 0, prompt);
  write_fake(cache, a, 0);
  const SeqId b = cache.fork(a);
  const std::vector<std::int32_t> next = {9};
  cache.append(a, 8, next);
  write_fake(cache, a, 8);
  cache.append(b, 8, next);
  write_fake(cache, b, 8);
  CHECK(cache.stats().cow_copies == 0);

  cache.erase(a);
  for (const BlockId blk : cache.block_table(b)) CHECK(cache.allocator().refcount(blk) == 1);
  CHECK(contents_error(cache, b).empty());
  CHECK(cache.free_blocks() == 5);
}

// ===========================================================================
// Prefix caching
// ===========================================================================

TEST_CASE("prefix caching: a hit reuses the blocks, matched token for token") {
  const std::int64_t bs = 4;
  PagedKVCache cache(2, 1, 2, bs, 16, true);
  const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const SeqId a = cache.create_with_prefix(prompt);
  CHECK(cache.length(a) == 0);  // nothing cached yet
  cache.append(a, 0, prompt);
  write_fake(cache, a, 0);
  cache.commit(a);
  cache.commit(a);  // idempotent
  CHECK(cache.stats().cached_blocks == 0);  // cached, but in use

  // The same first 8 tokens, then others: both full blocks match.
  const std::vector<std::int32_t> other = {1, 2, 3, 4, 5, 6, 7, 8, 20, 21, 22};
  const SeqId b = cache.create_with_prefix(other);
  CHECK(cache.length(b) == 8);
  CHECK(copy_of(cache.tokens(b)) == std::vector<std::int32_t>(other.begin(), other.begin() + 8));
  REQUIRE(cache.block_table(b).size() == 2);
  CHECK(cache.block_table(b)[0] == cache.block_table(a)[0]);
  CHECK(cache.block_table(b)[1] == cache.block_table(a)[1]);
  CHECK(cache.allocator().refcount(cache.block_table(a)[0]) == 2);
  CHECK(cache.stats().prefix_hit_tokens == 8);
  CHECK(contents_error(cache, b).empty());
  cache.append(b, 8, std::span(other).subspan(8));
  write_fake(cache, b, 8);
  CHECK(cache.stats().cow_copies == 0);  // a fresh block at 8

  // One token different in the second block: only the first matches.
  const std::vector<std::int32_t> differs = {1, 2, 3, 4, 5, 6, 0, 8, 9};
  const SeqId c = cache.create_with_prefix(differs);
  CHECK(cache.length(c) == 4);
  CHECK(cache.stats().prefix_hit_tokens == 12);

  // Without prefix caching, nothing ever matches.
  PagedKVCache plain(2, 1, 2, bs, 16, false);
  const SeqId p = plain.create_with_prefix(prompt);
  plain.append(p, 0, prompt);
  write_fake(plain, p, 0);
  plain.commit(p);
  CHECK(plain.length(plain.create_with_prefix(prompt)) == 0);
  CHECK(plain.stats().prefix_hit_tokens == 0);

  CHECK_THROWS_AS(cache.create_with_prefix(std::span<const std::int32_t>()),
                  std::invalid_argument);
}

TEST_CASE("prefix caching: at least one token is left to compute, and the next append copies") {
  const std::int64_t bs = 4;
  PagedKVCache cache(1, 1, 2, bs, 16, true);
  const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};  // exactly two blocks
  const SeqId a = cache.create_with_prefix(prompt);
  cache.append(a, 0, prompt);
  write_fake(cache, a, 0);
  cache.commit(a);

  // Every position is cached, but the last token's pass must still run.
  const SeqId b = cache.create_with_prefix(prompt);
  CHECK(cache.length(b) == 7);
  REQUIRE(cache.block_table(b).size() == 2);
  CHECK(cache.block_table(b)[1] == cache.block_table(a)[1]);
  CHECK_THROWS_AS(cache.k_slot(b, 0, 6), std::logic_error);  // shared and cached
  CHECK(cache.blocks_needed(b, 7, 1) == 1);                  // the copy
  cache.append(b, 7, std::span(prompt).subspan(7));
  write_fake(cache, b, 7);
  CHECK(cache.stats().cow_copies == 1);
  CHECK(cache.block_table(b)[1] != cache.block_table(a)[1]);
  CHECK(contents_error(cache, a).empty());
  CHECK(contents_error(cache, b).empty());

  // A one-token prompt matches nothing: it is all "the last token".
  const std::vector<std::int32_t> one = {1};
  CHECK(cache.length(cache.create_with_prefix(one)) == 0);

  // A cached block, even one only this sequence holds, is never written:
  // erase the others, then rewind a into its cached second block.
  cache.erase(b);
  CHECK(cache.allocator().refcount(cache.block_table(a)[1]) == 1);
  CHECK(contains(thrown<std::logic_error>([&] { cache.k_slot(a, 0, 5); }), "prefix cache"));
  const std::vector<std::int32_t> redo = {9, 9};
  CHECK(cache.blocks_needed(a, 6, 2) == 1);
  cache.append(a, 6, redo);
  write_fake(cache, a, 6);
  CHECK(cache.stats().cow_copies == 2);
  // The cached block kept its keys: the old prompt still matches it.
  const SeqId c = cache.create_with_prefix(concat(prompt, one));
  CHECK(cache.length(c) == 8);
  CHECK(contents_error(cache, c).empty());
}

TEST_CASE("prefix caching: released blocks are revived until evicted, oldest first") {
  const std::int64_t bs = 2;
  PagedKVCache cache(1, 1, 2, bs, 6, true);
  const std::vector<std::int32_t> p = {1, 2, 3, 4, 5};
  SeqId a = cache.create_with_prefix(p);
  cache.append(a, 0, p);
  write_fake(cache, a, 0);
  cache.commit(a);
  const std::vector<BlockId> a_blocks(cache.block_table(a).begin(), cache.block_table(a).end());
  cache.erase(a);
  PagedKVCacheStats st = cache.stats();
  CHECK(st.used_blocks == 0);
  CHECK(st.cached_blocks == 2);  // the two full blocks; the partial third is not cached

  // Revived: acquired straight off the free list.
  SeqId b = cache.create_with_prefix(p);
  CHECK(cache.length(b) == 4);
  CHECK(std::vector<BlockId>(cache.block_table(b).begin(), cache.block_table(b).end()) ==
        std::vector<BlockId>(a_blocks.begin(), a_blocks.begin() + 2));
  CHECK(cache.stats().used_blocks == 2);
  CHECK(contents_error(cache, b).empty());
  cache.erase(b);

  // Release order is last block first, so a sequence's deepest blocks are
  // evicted before its first. The free list is now: the never-used blocks
  // 3, 4, 5, then 2 (a's partial block), then a's second block, then its
  // first. Taking five blocks evicts the second; the first still matches.
  const SeqId filler = cache.create();
  const std::vector<std::int32_t> ten(10, 9);
  cache.append(filler, 0, ten);
  write_fake(cache, filler, 0);
  CHECK(cache.stats().cached_blocks == 1);
  b = cache.create_with_prefix(p);
  CHECK(cache.length(b) == 2);
  CHECK(cache.block_table(b)[0] == a_blocks[0]);
  CHECK(contents_error(cache, b).empty());
  cache.erase(b);

  // Taking the last free block evicts the first too.
  cache.append(filler, 10, std::span(ten).first(1));
  CHECK(cache.stats().cached_blocks == 0);
  CHECK(cache.length(cache.create_with_prefix(p)) == 0);
}

TEST_CASE("prefix caching: a repeated block-aligned prompt caches copies, which serve in turn") {
  // A hit on an 8-token prompt stops at 7 positions, so the last token's
  // pass copies the cached second block and rewrites its last slot, and
  // commit() caches the copy under the same key as the original. Kept on
  // purpose, as vLLM keeps blocks of equal hash: a lookup takes the oldest,
  // the copies cost no pool capacity (cached blocks are free blocks), and
  // each one serves once the blocks before it are evicted.
  const std::int64_t bs = 4;
  PagedKVCache cache(1, 1, 2, bs, 6, true);
  const std::vector<std::int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
  const SeqId a = cache.create_with_prefix(prompt);
  cache.append(a, 0, prompt);
  write_fake(cache, a, 0);
  cache.commit(a);
  const BlockId first = cache.block_table(a)[0];
  std::vector<BlockId> second = {cache.block_table(a)[1]};
  cache.erase(a);

  for (int repeat = 0; repeat < 3; ++repeat) {
    const SeqId s = cache.create_with_prefix(prompt);
    REQUIRE(cache.length(s) == 7);
    CHECK(cache.block_table(s)[1] == second.front());  // the original, the oldest
    cache.append(s, 7, std::span(prompt).subspan(7));
    write_fake(cache, s, 7);
    cache.commit(s);
    second.push_back(cache.block_table(s)[1]);
    cache.erase(s);
  }
  CHECK(cache.stats().cow_copies == 3);
  CHECK(cache.stats().cached_blocks == 5);  // the first block, the second and 3 copies

  // Fill blocks until the original second block is evicted: the next hit
  // takes the oldest copy left, and reads the prompt's keys and values.
  const SeqId filler = cache.create();
  std::vector<std::int32_t> held;
  while (std::find(cache.block_table(filler).begin(), cache.block_table(filler).end(),
                   second.front()) == cache.block_table(filler).end()) {
    const std::vector<std::int32_t> block(static_cast<std::size_t>(bs), 9);
    cache.append(filler, cache.length(filler), block);
    write_fake(cache, filler, cache.length(filler) - bs);
  }
  const auto in_filler = [&](BlockId b) {
    return std::find(cache.block_table(filler).begin(), cache.block_table(filler).end(), b) !=
           cache.block_table(filler).end();
  };
  REQUIRE_FALSE(in_filler(first));
  const auto left = std::find_if_not(second.begin() + 1, second.end(), in_filler);
  REQUIRE(left != second.end());
  const SeqId hit = cache.create_with_prefix(prompt);
  CHECK(cache.length(hit) == 7);
  CHECK(cache.block_table(hit)[0] == first);
  CHECK(cache.block_table(hit)[1] == *left);
  CHECK(contents_error(cache, hit).empty());
}

TEST_CASE("prefix caching: with every block's hash colliding, only the exact chain matches") {
  const HashOverride collide(colliding_hash);
  const std::int64_t bs = 2;
  PagedKVCache cache(1, 1, 2, bs, 16, true);
  // The same block of tokens {7, 7} first in one sequence and second in
  // another: equal tokens, equal (colliding) keys, different prefixes.
  const std::vector<std::int32_t> x_first = {7, 7, 1, 1, 0};
  const std::vector<std::int32_t> x_second = {3, 3, 7, 7, 0};
  for (const auto* prompt : {&x_first, &x_second}) {
    const SeqId s = cache.create_with_prefix(*prompt);
    REQUIRE(cache.length(s) == 0);
    cache.append(s, 0, *prompt);
    write_fake(cache, s, 0);
    cache.commit(s);
  }
  // {3, 3} heads only the second; {7, 7} after it must be its own block,
  // not the first sequence's {7, 7}, whose keys belong to another prefix.
  const std::vector<std::int32_t> q1 = {3, 3, 7, 7, 1, 1, 0};
  const SeqId s1 = cache.create_with_prefix(q1);
  CHECK(cache.length(s1) == 4);
  CHECK(contents_error(cache, s1).empty());
  const std::vector<std::int32_t> q2 = {7, 7, 7, 7, 0};
  const SeqId s2 = cache.create_with_prefix(q2);
  CHECK(cache.length(s2) == 2);
  CHECK(contents_error(cache, s2).empty());
  const std::vector<std::int32_t> q3 = {1, 1, 7, 7, 0};
  CHECK(cache.length(cache.create_with_prefix(q3)) == 0);
}

// ===========================================================================
// The random runs: every invariant after every operation
// ===========================================================================

namespace {

struct FuzzConfig {
  std::int64_t block_size;
  std::int64_t n_blocks;
  bool prefix_caching;
  std::uint64_t seed;
};

struct FuzzResult {
  std::vector<std::string> trace;  ///< what each operation did, for comparing runs
  std::int64_t failed_appends = 0;
  PagedKVCacheStats stats;
};

/// One fixed-seed random run, checking the invariants after every operation.
/// Tokens come from a vocabulary of 3, so prompts share prefixes often.
FuzzResult fuzz(const FuzzConfig& cfg, int steps) {
  const std::string where = "block_size " + std::to_string(cfg.block_size) + ", " +
                            std::to_string(cfg.n_blocks) + " blocks, prefix caching " +
                            (cfg.prefix_caching ? "on" : "off") + ", seed " +
                            std::to_string(cfg.seed);
  PagedKVCache cache(2, 2, 3, cfg.block_size, cfg.n_blocks, cfg.prefix_caching);
  std::map<SeqId, std::vector<std::int32_t>> expected;
  std::mt19937_64 rng(cfg.seed);
  FuzzResult out;
  const auto below = [&](std::int64_t n) {
    if (n <= 0) return std::int64_t{0};
    return static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(n));
  };
  const auto random_tokens = [&](std::int64_t n) {
    std::vector<std::int32_t> t(static_cast<std::size_t>(n));
    for (std::int32_t& x : t) x = static_cast<std::int32_t>(rng() % 3);
    return t;
  };
  const auto pick = [&]() {
    auto it = expected.begin();
    std::advance(it, below(static_cast<std::int64_t>(expected.size())));
    return it->first;
  };
  const std::int64_t bs = cfg.block_size;
  constexpr std::size_t kMaxSeqs = 8;

  // A pass over positions [start, start + tokens.size()): append, write,
  // and (usually) commit. Returns false, having checked that nothing
  // changed, if the pool could not supply the blocks.
  const auto pass = [&](SeqId seq, std::int64_t start, const std::vector<std::int32_t>& toks) {
    const std::int64_t needed =
        cache.blocks_needed(seq, start, static_cast<std::int64_t>(toks.size()));
    std::vector<SeqId> live;
    for (const auto& kv : expected) live.push_back(kv.first);
    const Snapshot before = Snapshot::of(cache, live);
    try {
      cache.append(seq, start, toks);
    } catch (const std::runtime_error&) {
      // blocks_needed() <= free_blocks() guarantees success.
      REQUIRE_MESSAGE(needed > before.free_blocks, where);
      REQUIRE_MESSAGE(Snapshot::of(cache, live) == before,
                      where << ": a failed append changed the cache");
      ++out.failed_appends;
      return false;
    }
    std::vector<std::int32_t>& e = expected[seq];
    e.resize(static_cast<std::size_t>(start));
    e.insert(e.end(), toks.begin(), toks.end());
    write_fake(cache, seq, start);  // throws if append left a block unwritable
    if (below(5) != 0) cache.commit(seq);
    return true;
  };

  for (int step = 0; step < steps; ++step) {
    std::string op;
    const std::int64_t r = below(100);
    if (expected.empty() || (r < 10 && expected.size() < kMaxSeqs)) {
      const SeqId s = cache.create();
      expected[s] = {};
      op = "create " + std::to_string(s);
    } else if (r < 25 && expected.size() < kMaxSeqs) {
      // A prompt that often begins like a live sequence, then a pass for
      // what the cache did not hold, as Model::forward would run it.
      std::vector<std::int32_t> prompt;
      const std::vector<std::int32_t>& base = expected[pick()];
      if (!base.empty() && below(10) < 7) {
        const std::int64_t keep = 1 + below(static_cast<std::int64_t>(base.size()));
        prompt.assign(base.begin(), base.begin() + keep);
      }
      const std::vector<std::int32_t> extra =
          random_tokens(below(2 * bs + 1) + (prompt.empty() ? 1 : 0));
      prompt.insert(prompt.end(), extra.begin(), extra.end());
      const SeqId s = cache.create_with_prefix(prompt);
      const std::int64_t m = cache.length(s);
      REQUIRE_MESSAGE(m < static_cast<std::int64_t>(prompt.size()), where);
      REQUIRE_MESSAGE((m % bs == 0 || m == static_cast<std::int64_t>(prompt.size()) - 1), where);
      if (!cfg.prefix_caching) REQUIRE_MESSAGE(m == 0, where);
      expected[s] = std::vector<std::int32_t>(prompt.begin(), prompt.begin() + m);
      const bool ok = pass(s, m, std::vector<std::int32_t>(prompt.begin() + m, prompt.end()));
      op = "create_with_prefix " + std::to_string(s) + " m=" + std::to_string(m) +
           (ok ? " computed" : " pool full");
    } else if (r < 35 && expected.size() < kMaxSeqs) {
      const SeqId parent = pick();
      const SeqId s = cache.fork(parent);
      expected[s] = expected[parent];
      op = "fork " + std::to_string(parent) + " -> " + std::to_string(s);
    } else if (r < 65) {
      const SeqId s = pick();
      const auto len = static_cast<std::int64_t>(expected[s].size());
      // Mostly at the end; sometimes a rewind, as a rejected draft is.
      const std::int64_t start = below(10) < 6 ? len : len - below(std::min(len, 2 * bs) + 1);
      const bool ok = pass(s, start, random_tokens(1 + below(2 * bs + 1)));
      op = "append " + std::to_string(s) + " at " + std::to_string(start) +
           (ok ? "" : " pool full");
    } else if (r < 75) {
      const SeqId s = pick();
      const std::int64_t len = below(static_cast<std::int64_t>(expected[s].size()) + 1);
      cache.truncate(s, len);
      expected[s].resize(static_cast<std::size_t>(len));
      op = "truncate " + std::to_string(s) + " to " + std::to_string(len);
    } else if (r < 85) {
      const SeqId s = pick();
      cache.erase(s);
      expected.erase(s);
      op = "erase " + std::to_string(s);
    } else if (r < 90) {
      const SeqId s = pick();
      cache.commit(s);
      op = "commit " + std::to_string(s);
    } else {
      // Invariant 3: a shared block refuses to be written.
      const SeqId s = pick();
      const auto len = static_cast<std::int64_t>(expected[s].size());
      op = "probe " + std::to_string(s);
      if (len > 0) {
        const std::int64_t pos = below(len);
        const BlockId b = cache.block_table(s)[static_cast<std::size_t>(pos / bs)];
        if (cache.allocator().refcount(b) > 1) {
          REQUIRE_THROWS_AS_MESSAGE(cache.k_slot(s, below(2), pos), std::logic_error, where);
        }
      }
    }
    const PagedKVCacheStats st = cache.stats();
    std::string tables;
    for (const auto& kv : expected) {
      tables += " [";
      for (const BlockId b : cache.block_table(kv.first)) tables += std::to_string(b) + ",";
      tables += "]";
    }
    out.trace.push_back(op + tables + " cached=" + std::to_string(st.cached_blocks) +
                        " cow=" + std::to_string(st.cow_copies));
    const std::string error = invariant_error(cache, expected);
    REQUIRE_MESSAGE(error.empty(), where << ", step " << step << " (" << op << "): " << error);
  }
  out.stats = cache.stats();
  return out;
}

}  // namespace

TEST_CASE("random runs keep all five invariants, with and without prefix caching") {
  for (const std::int64_t bs : {1, 3, 4, 7, 16}) {
    for (const bool caching : {false, true}) {
      for (const std::uint64_t seed : {1u, 2u}) {
        // Enough blocks for a few sequences, few enough that appends fail.
        const FuzzConfig cfg{bs, std::max<std::int64_t>(12, 48 / bs), caching, seed};
        const FuzzResult r = fuzz(cfg, 1500);
        CAPTURE(bs);
        CAPTURE(caching);
        CAPTURE(seed);
        // The run reached the interesting paths. (With one position per
        // block every append starts on a fresh block: nothing to copy.)
        CHECK(r.failed_appends > 0);
        CHECK((r.stats.cow_copies > 0) == (bs > 1));
        if (caching) CHECK(r.stats.prefix_hit_tokens > 0);
      }
    }
  }
}

TEST_CASE("random runs: a hash under which every block collides changes nothing") {
  for (const std::int64_t bs : {1, 4, 7}) {
    CAPTURE(bs);
    const FuzzConfig cfg{bs, std::max<std::int64_t>(12, 48 / bs), true, 3};
    const FuzzResult real = fuzz(cfg, 1000);
    FuzzResult collided;
    {
      const HashOverride collide(colliding_hash);
      collided = fuzz(cfg, 1000);
    }
    REQUIRE(real.trace.size() == collided.trace.size());
    for (std::size_t i = 0; i < real.trace.size(); ++i) {
      if (real.trace[i] != collided.trace[i]) {
        FAIL_CHECK("step " << i << " differs:\n  real hash: " << real.trace[i]
                           << "\n  colliding: " << collided.trace[i]);
        break;
      }
    }
    CHECK(real.stats.prefix_hit_tokens > 0);
  }
}

// ===========================================================================
// Stats
// ===========================================================================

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

TEST_CASE("stats() on the hand-computed case: two sequences of 20 sharing their first 16") {
  PagedKVCache cache(2, 1, 4, 16, 8);
  const SeqId a = cache.create();
  std::vector<std::int32_t> toks(20);
  for (std::size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<std::int32_t>(i);
  cache.append(a, 0, toks);
  write_fake(cache, a, 0);
  const SeqId b = cache.fork(a);
  // b rewrites positions [16, 20): rewinding to 16 drops its reference to
  // the tail block, so it takes a fresh one and copies nothing.
  const std::vector<std::int32_t> other = {0, 1, 2, 3};
  cache.append(b, 16, other);
  write_fake(cache, b, 16);

  const PagedKVCacheStats st = cache.stats();
  CHECK(st.block_size == 16);
  CHECK(st.n_blocks == 8);
  CHECK(st.sequences == 2);
  CHECK(st.used_blocks == 3);
  CHECK(st.free_blocks == 5);
  CHECK(st.shared_blocks == 1);
  CHECK(st.logical_tokens == 40);
  CHECK(st.slots_used == 24);
  CHECK(st.slots_allocated == 48);
  CHECK(st.cow_copies == 0);
  CHECK(st.cached_blocks == 0);
  CHECK(st.bytes_per_block == 2u * 2 * 16 * 4 * sizeof(float));
  CHECK(st.bytes_used == 3 * st.bytes_per_block);
  CHECK(st.internal_fragmentation() == doctest::Approx(0.5));
  CHECK(st.sharing_factor() == doctest::Approx(40.0 / 24.0));
}

// ===========================================================================
// gather() and paged_attention
// ===========================================================================

namespace {

/// A sequence of `len` positions whose K/V are random N(0, 1) values,
/// written through k_slot / v_slot (scaled keys, so the softmax is peaked).
SeqId random_sequence(PagedKVCache& cache, std::int64_t len, std::uint64_t seed) {
  const SeqId s = cache.create();
  const std::vector<std::int32_t> toks = random_ids(static_cast<std::size_t>(len), 100, seed);
  cache.append(s, 0, toks);
  const std::int64_t slot = cache.n_kv_heads() * cache.head_dim();
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (std::int64_t l = 0; l < cache.n_layers(); ++l) {
    for (std::int64_t pos = 0; pos < len; ++pos) {
      float* k = cache.k_slot(s, l, pos);
      float* v = cache.v_slot(s, l, pos);
      for (std::int64_t e = 0; e < slot; ++e) {
        k[e] = 3.0f * dist(rng);
        v[e] = dist(rng);
      }
    }
  }
  cache.commit(s);
  return s;
}

/// Leaves every block of a fresh cache free, queued in `order` (each block
/// id once), so that the sequence made next takes order[0], order[1], ... as
/// it grows: one single-block sequence per block (a fresh cache hands the
/// b-th one block b), erased in that order.
void queue_free_list(PagedKVCache& cache, std::span<const BlockId> order) {
  REQUIRE(static_cast<std::int64_t>(order.size()) == cache.n_blocks());
  const std::vector<std::int32_t> one_block(static_cast<std::size_t>(cache.block_size()), 0);
  std::vector<SeqId> holder;
  for (std::int64_t b = 0; b < cache.n_blocks(); ++b) {
    holder.push_back(cache.create());
    cache.append(holder.back(), 0, one_block);
    REQUIRE(cache.block_table(holder.back())[0] == static_cast<BlockId>(b));
  }
  for (const BlockId b : order) cache.erase(holder[static_cast<std::size_t>(b)]);
}

/// Leaves every block of a fresh cache free but queued in a shuffled order
/// rather than by ascending id, so that the block tables of sequences made
/// next are not the identity: a Fisher-Yates order drawn from mt19937_64's
/// raw output (the same on every standard library).
void scramble_free_list(PagedKVCache& cache, std::uint64_t seed) {
  std::vector<BlockId> order(static_cast<std::size_t>(cache.n_blocks()));
  std::iota(order.begin(), order.end(), 0);
  std::mt19937_64 rng(seed);
  for (std::size_t i = order.size(); i > 1; --i) {
    std::swap(order[i - 1], order[static_cast<std::size_t>(rng() % i)]);
  }
  queue_free_list(cache, order);
}

/// How much of a block table goes on with the next block of the pool
/// (table[i + 1] == table[i] + 1), which is where PagedKeys merges runs.
enum class Merges { kAll, kSome, kNone };

/// Adjacent table entries that PagedKeys merges.
std::int64_t merges_in(std::span<const BlockId> table) {
  std::int64_t merges = 0;
  for (std::size_t i = 0; i + 1 < table.size(); ++i) merges += table[i + 1] == table[i] + 1;
  return merges;
}

/// Checks that `table` merges as `expected` says.
void check_merges(std::span<const BlockId> table, Merges expected, const std::string& label) {
  const std::int64_t merges = merges_in(table);
  const auto pairs = static_cast<std::int64_t>(table.size()) - 1;
  INFO(label << ": " << merges << " of " << pairs << " adjacent pairs merge");
  switch (expected) {
    case Merges::kAll: CHECK(merges == pairs); break;
    case Merges::kSome: CHECK((merges > 0 && merges < pairs)); break;
    case Merges::kNone: CHECK(merges == 0); break;
  }
}

/// An order to queue a pool's free list in (see queue_free_list), and how
/// much of any prefix of it, the table of the sequence made next, merges.
struct Layout {
  std::string name;
  std::vector<BlockId> order;  ///< every block id of the pool, once
  Merges merges;               ///< of a prefix of more than a dozen blocks
};

/// For a pool of n_blocks > 3:
///   contiguous         0, 1, 2, ...: what a fresh pool hands out
///   contiguous from 3  3, 4, ..., then 0, 1, 2: one run off the pool's start
///   partly contiguous  ascending stretches of 1 to 9 blocks in a shuffled
///                      order, every third stretch reversed
///   descending         n_blocks - 1, ..., 0: neighbours adjacent in the
///                      pool, but in the order that must not merge
///   strided            i * stride mod n_blocks, the stride coprime to
///                      n_blocks and neither 1 nor -1 mod it: no neighbours
///                      adjacent (left out where no such stride exists)
std::vector<Layout> block_layouts(std::int64_t n_blocks, std::uint64_t seed) {
  const auto n = static_cast<std::size_t>(n_blocks);
  REQUIRE(n > 3);
  std::vector<BlockId> ascending(n);
  std::iota(ascending.begin(), ascending.end(), 0);
  std::vector<Layout> layouts;
  layouts.push_back({"contiguous", ascending, Merges::kAll});

  std::vector<BlockId> from_3 = ascending;
  std::rotate(from_3.begin(), from_3.begin() + 3, from_3.end());
  layouts.push_back({"contiguous from block 3", from_3, Merges::kAll});

  constexpr std::size_t kStretch[] = {3, 1, 4, 1, 5, 9, 2, 6};
  std::vector<std::vector<BlockId>> stretches;
  for (std::size_t at = 0, i = 0; at < n; ++i) {
    const std::size_t len = std::min(kStretch[i % std::size(kStretch)], n - at);
    const auto first = ascending.begin() + static_cast<std::ptrdiff_t>(at);
    stretches.emplace_back(first, first + static_cast<std::ptrdiff_t>(len));
    if (i % 3 == 2) std::reverse(stretches.back().begin(), stretches.back().end());
    at += len;
  }
  std::mt19937_64 rng(seed);
  for (std::size_t i = stretches.size(); i > 1; --i) {
    std::swap(stretches[i - 1], stretches[static_cast<std::size_t>(rng() % i)]);
  }
  std::vector<BlockId> partly;
  for (const std::vector<BlockId>& s : stretches) partly.insert(partly.end(), s.begin(), s.end());
  layouts.push_back({"partly contiguous", partly, Merges::kSome});

  layouts.push_back({"descending", {ascending.rbegin(), ascending.rend()}, Merges::kNone});

  for (std::size_t stride = 2; stride + 1 < n; ++stride) {
    if (std::gcd(stride, n) != 1) continue;
    std::vector<BlockId> strided(n);
    for (std::size_t i = 0; i < n; ++i) strided[i] = static_cast<BlockId>(i * stride % n);
    layouts.push_back({"strided by " + std::to_string(stride), strided, Merges::kNone});
    break;
  }
  return layouts;
}

/// One run of PagedKeys::for_each_run: the offset of its first key in the
/// range, where its keys and values start (floats past PagedKeys::k and
/// ::v), their strides, and its length.
struct Run {
  std::int64_t offset, k_at, k_stride, v_at, v_stride, count;
  bool operator==(const Run&) const = default;
};

std::string describe(const std::vector<Run>& runs) {
  std::string s;
  for (const Run& r : runs) {
    s += "{" + std::to_string(r.offset) + ": k+" + std::to_string(r.k_at) + "/" +
         std::to_string(r.k_stride) + " v+" + std::to_string(r.v_at) + "/" +
         std::to_string(r.v_stride) + " x" + std::to_string(r.count) + "} ";
  }
  return s;
}

/// The runs `keys` hands out for keys [begin, begin + n).
std::vector<Run> runs_of(const paged_detail::PagedKeys& keys, std::int64_t begin,
                         std::int64_t n) {
  std::vector<Run> runs;
  keys.for_each_run(begin, n,
                    [&](std::int64_t offset, const float* k, std::int64_t k_stride,
                        const float* v, std::int64_t v_stride, std::int64_t count) {
                      runs.push_back({offset, k - keys.k, k_stride, v - keys.v, v_stride, count});
                    });
  return runs;
}

/// The runs for_each_run must hand out, worked out key by key: key j starts
/// table[j / block_size] * block_size * slot_floats + j % block_size *
/// slot_floats floats into the layer, and a run goes on exactly as long as
/// each key starts slot_floats past the one before.
std::vector<Run> maximal_runs(std::span<const BlockId> table, std::int64_t block_size,
                              std::int64_t slot_floats, std::int64_t begin, std::int64_t n) {
  std::vector<Run> runs;
  for (std::int64_t i = 0; i < n; ++i) {
    const std::int64_t j = begin + i;
    const std::int64_t at =
        (std::int64_t{table[static_cast<std::size_t>(j / block_size)]} * block_size +
         j % block_size) *
        slot_floats;
    if (!runs.empty() && runs.back().k_at + runs.back().count * slot_floats == at) {
      ++runs.back().count;
    } else {
      runs.push_back({i, at, slot_floats, at, slot_floats, 1});
    }
  }
  return runs;
}

/// Checks paged_attention on layer 1 of `seq` against ops::attention on
/// gather()'s copy, bit for bit and at every thread count, and against
/// ref::attention within tol::kAttention.
void check_paged_attention(const PagedKVCache& cache, SeqId seq, const Tensor& q,
                           std::int64_t start_pos, const std::string& label) {
  const std::int64_t len = cache.length(seq);
  const float scale = 1.0f / std::sqrt(static_cast<float>(cache.head_dim()));
  Tensor k = Tensor::empty(Shape{len, cache.n_kv_heads(), cache.head_dim()});
  Tensor v = Tensor::empty(Shape{len, cache.n_kv_heads(), cache.head_dim()});
  cache.gather(seq, 1, k, v);
  Tensor contiguous = Tensor::zeros(q.shape());
  ops::attention(q, k, v, start_pos, scale, contiguous);
  Tensor reference = Tensor::zeros(q.shape());
  ref::attention(q, k, v, start_pos, scale, reference);

  const Tensor paged = check_thread_invariant(label, [&] {
    Tensor out = Tensor::empty(q.shape());
    std::fill_n(out.f32(), out.numel(), std::numeric_limits<float>::quiet_NaN());
    paged_attention(q, cache, seq, 1, start_pos, scale, out);
    return out;
  });
  const std::span<const float> got(paged.f32(), static_cast<std::size_t>(paged.numel()));
  check_bitwise(got, {contiguous.f32(), got.size()}, label + ": paged vs ops::attention");
  assert_allclose(paged, reference, tol::kAttention, label + ": paged vs ref::attention");
}

}  // namespace

TEST_CASE("gather() copies a sequence into the view KVCache::k would give, and checks it") {
  PagedKVCache cache(2, 3, 4, 5, 8);
  const SeqId s = random_sequence(cache, 13, 1);
  Tensor k = Tensor::empty(Shape{13, 3, 4});
  Tensor v = Tensor::empty(Shape{13, 3, 4});
  cache.gather(s, 1, k, v);
  for (std::int64_t pos = 0; pos < 13; ++pos) {
    const BlockId b = cache.block_table(s)[static_cast<std::size_t>(pos / 5)];
    const Tensor kb = cache.k_block(1, b);
    const Tensor vb = cache.v_block(1, b);
    CHECK(std::memcmp(k.f32() + pos * 12, kb.f32() + (pos % 5) * 12, 12 * sizeof(float)) == 0);
    CHECK(std::memcmp(v.f32() + pos * 12, vb.f32() + (pos % 5) * 12, 12 * sizeof(float)) == 0);
  }

  Tensor wrong_len = Tensor::empty(Shape{12, 3, 4});
  Tensor wrong_dtype = Tensor::empty(Shape{13, 3, 4}, DType::BF16);
  Tensor strided = Tensor::empty(Shape{13, 6, 4}).slice(1, 0, 3);
  Tensor rank2 = Tensor::empty(Shape{13, 12});
  CHECK_THROWS_AS(cache.gather(s, 0, wrong_len, v), std::invalid_argument);
  CHECK_THROWS_AS(cache.gather(s, 0, k, wrong_len), std::invalid_argument);
  CHECK_THROWS_AS(cache.gather(s, 0, wrong_dtype, v), std::invalid_argument);
  CHECK_THROWS_AS(cache.gather(s, 0, rank2, v), std::invalid_argument);
  CHECK_THROWS_AS(cache.gather(s, 0, k, strided), std::invalid_argument);
  CHECK_THROWS_AS(cache.gather(s, 2, k, v), std::out_of_range);
  CHECK_THROWS_AS(cache.gather(s, -1, k, v), std::out_of_range);
  CHECK_THROWS_AS(cache.k_block(0, 8), std::out_of_range);
  CHECK_THROWS_AS(cache.v_block(0, -1), std::out_of_range);
  CHECK_THROWS_AS(cache.k_block(2, 0), std::out_of_range);
}

TEST_CASE("paged_attention is ops::attention on gather()'s copy, bit for bit; close to ref") {
  struct Case {
    std::int64_t n_q_heads, n_kv_heads, head_dim;
  };
  // GQA groups of 1, 2, 3 and 5 (two tiles); head_dim below, at and past
  // the 32-float slice, and not a multiple of it.
  const Case cases[] = {{2, 2, 4}, {4, 2, 36}, {9, 3, 64}, {10, 2, 33}};
  std::uint64_t seed = 100;
  for (const Case& c : cases) {
    for (const std::int64_t bs : {1, 5, 16, 128, 130}) {
      // Lengths that do and do not divide the block size, past one key
      // block of the kernel (128) and into a third.
      for (const std::int64_t len : {1, 16, 37, 300}) {
        for (const std::int64_t n_tokens : {std::int64_t{1}, std::min<std::int64_t>(len, 7)}) {
          const std::int64_t start_pos = len - n_tokens;
          PagedKVCache cache(2, c.n_kv_heads, c.head_dim, bs, ceil_div(len, bs) + 1);
          // A fresh cache would hand out blocks 0, 1, 2, ...: a kernel that
          // ignored the block table would pass.
          scramble_free_list(cache, ++seed);
          const SeqId s = random_sequence(cache, len, ++seed);
          const std::span<const BlockId> table = cache.block_table(s);
          bool identity = true;
          for (std::size_t i = 0; i < table.size(); ++i) {
            identity = identity && table[i] == static_cast<BlockId>(i);
          }
          if (table.size() > 1) CHECK_FALSE(identity);
          const Tensor q = random_tensor(Shape{n_tokens, c.n_q_heads, c.head_dim}, ++seed);
          const std::string label = "q heads " + std::to_string(c.n_q_heads) + ", kv heads " +
                                    std::to_string(c.n_kv_heads) + ", head_dim " +
                                    std::to_string(c.head_dim) + ", block_size " +
                                    std::to_string(bs) + ", length " + std::to_string(len) +
                                    ", " + std::to_string(n_tokens) + " rows";
          check_paged_attention(cache, s, q, start_pos, label);
        }
      }
    }
  }
}

TEST_CASE("paged_attention pairs prefill rows exactly as ops::attention does") {
  // The kernel takes a prefill's rows two at a time, and the second row of
  // a pair reads one key the first must not, its own. That key goes through
  // runs of its own, which a block table can place anywhere: block size 1
  // over a scrambled table makes nearly every key its own run (PagedKeys
  // merges only where the table happens to continue in the pool), and the
  // start positions put some pair's edge key first in a 128-key block
  // (start + t0 + 1 = 128) or first in a cache block. GQA groups 1 to 4,
  // odd and even row counts. The paged pass must stay bit for bit
  // ops::attention on gather()'s copy, close to ref, and every row of it bit
  // for bit the one-row paged pass at its position.
  //
  // One KV head of head_dim 1 puts consecutive slots' values one float
  // apart, the layout in which run_weighted_sum's trailing elements were
  // vectorized with a rounding that depended on the run's length, so that
  // the runs' ends showed in the result (test_attention.cpp has the BUG
  // note). Those cases failed in release before the fix.
  struct Case {
    std::int64_t n_q_heads, n_kv_heads, head_dim;
  };
  const Case cases[] = {{2, 2, 64}, {4, 2, 64}, {9, 3, 64}, {8, 2, 64},
                        {8, 2, 17}, {1, 1, 1},  {3, 1, 1}};
  struct Pass {
    std::int64_t n_tokens, start_pos;
  };
  const Pass passes[] = {{1, 0}, {3, 0}, {2, 127}, {5, 126}, {8, 125}, {13, 120}, {7, 250}};
  std::uint64_t seed = 300;
  for (const Case& c : cases) {
    for (const std::int64_t bs : {1, 3, 16, 128}) {
      for (const Pass& p : passes) {
        const std::int64_t len = p.start_pos + p.n_tokens;
        PagedKVCache cache(2, c.n_kv_heads, c.head_dim, bs, ceil_div(len, bs) + 1);
        scramble_free_list(cache, ++seed);
        const SeqId s = random_sequence(cache, len, ++seed);
        const Tensor q = random_tensor(Shape{p.n_tokens, c.n_q_heads, c.head_dim}, ++seed);
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
        const std::string label =
            "q heads " + std::to_string(c.n_q_heads) + ", kv heads " +
            std::to_string(c.n_kv_heads) + ", head_dim " + std::to_string(c.head_dim) +
            ", block_size " + std::to_string(bs) + ", " + std::to_string(p.n_tokens) +
            " rows after " + std::to_string(p.start_pos);

        Tensor k = Tensor::empty(Shape{len, c.n_kv_heads, c.head_dim});
        Tensor v = Tensor::empty(Shape{len, c.n_kv_heads, c.head_dim});
        cache.gather(s, 1, k, v);
        Tensor contiguous = Tensor::zeros(q.shape());
        ops::attention(q, k, v, p.start_pos, scale, contiguous);
        Tensor reference = Tensor::zeros(q.shape());
        ref::attention(q, k, v, p.start_pos, scale, reference);

        const auto paged_pass = [&] {
          Tensor out = Tensor::empty(q.shape());
          std::fill_n(out.f32(), out.numel(), std::numeric_limits<float>::quiet_NaN());
          paged_attention(q, cache, s, 1, p.start_pos, scale, out);
          return out;
        };
        // Every thread count for one block size keeps the suite light.
        const Tensor paged = bs == 3 ? check_thread_invariant(label, paged_pass) : paged_pass();
        const std::span<const float> got(paged.f32(), static_cast<std::size_t>(paged.numel()));
        check_bitwise(got, {contiguous.f32(), got.size()}, label + ": paged vs ops::attention");
        assert_allclose(paged, reference, tol::kAttention, label + ": paged vs ref::attention");

        const std::int64_t row_floats = c.n_q_heads * c.head_dim;
        for (std::int64_t t = 0; t < p.n_tokens; ++t) {
          Tensor row = Tensor::empty(Shape{1, c.n_q_heads, c.head_dim});
          std::fill_n(row.f32(), row.numel(), std::numeric_limits<float>::quiet_NaN());
          paged_attention(q.slice(0, t, 1), cache, s, 1, p.start_pos + t, scale, row);
          check_bitwise({row.f32(), static_cast<std::size_t>(row_floats)},
                        got.subspan(static_cast<std::size_t>(t * row_floats),
                                    static_cast<std::size_t>(row_floats)),
                        label + ": row " + std::to_string(t) + " vs the one-row pass");
        }
      }
    }
  }
}

TEST_CASE("paged_attention splits long rows as ops::attention does, at any thread count") {
  // At 2048 keys a row is computed in splits of 256 keys, spread over the
  // threads when the pass has fewer (row pair, KV head) units than threads
  // (3 and 6 here with SmolLM2's three KV heads, 1 and 2 with one). A split
  // starts at a multiple of 256 keys whatever the block size, so paged and
  // contiguous fold the same partials: bit for bit, with both
  // thread-invariant. Block sizes 16 (which divides a split) and 130 (which
  // does not, so splits start and end mid block), over shuffled tables.
  // SmolLM2's heads, and one KV head of head_dim 1 (see the case above).
  struct Case {
    std::int64_t n_q_heads, n_kv_heads, head_dim;
  };
  const std::int64_t len = 2048;
  std::uint64_t seed = 200;
  for (const Case& c : {Case{9, 3, 64}, Case{3, 1, 1}}) {
    for (const std::int64_t bs : {16, 130}) {
      for (const std::int64_t n_tokens : {1, 3}) {
        const std::int64_t start_pos = len - n_tokens;
        PagedKVCache cache(2, c.n_kv_heads, c.head_dim, bs, ceil_div(len, bs) + 1);
        scramble_free_list(cache, ++seed);
        const SeqId s = random_sequence(cache, len, ++seed);
        const Tensor q = random_tensor(Shape{n_tokens, c.n_q_heads, c.head_dim}, ++seed);
        const std::string label = "kv heads " + std::to_string(c.n_kv_heads) + ", head_dim " +
                                  std::to_string(c.head_dim) + ", block_size " +
                                  std::to_string(bs) + ", " + std::to_string(n_tokens) +
                                  " rows ending at " + std::to_string(len) + " keys";

        Tensor k = Tensor::empty(Shape{len, c.n_kv_heads, c.head_dim});
        Tensor v = Tensor::empty(Shape{len, c.n_kv_heads, c.head_dim});
        cache.gather(s, 1, k, v);
        const auto nan_filled = [&] {
          Tensor out = Tensor::empty(q.shape());
          std::fill_n(out.f32(), out.numel(), std::numeric_limits<float>::quiet_NaN());
          return out;
        };
        const Tensor contiguous = check_thread_invariant(label + ", ops::attention", [&] {
          Tensor out = nan_filled();
          ops::attention(q, k, v, start_pos, 0.125f, out);
          return out;
        });
        const Tensor paged = check_thread_invariant(label + ", paged_attention", [&] {
          Tensor out = nan_filled();
          paged_attention(q, cache, s, 1, start_pos, 0.125f, out);
          return out;
        });
        const std::span<const float> got(paged.f32(), static_cast<std::size_t>(paged.numel()));
        check_bitwise(got, {contiguous.f32(), got.size()}, label + ": paged vs ops::attention");
        Tensor reference = Tensor::zeros(q.shape());
        ref::attention(q, k, v, start_pos, 0.125f, reference);
        assert_allclose(paged, reference, tol::kAttention, label + ": paged vs ref::attention");
      }
    }
  }
}

TEST_CASE("paged_attention reads shared blocks, and checks its arguments as ops::attention does") {
  PagedKVCache cache(2, 2, 8, 4, 16);
  const SeqId a = random_sequence(cache, 10, 1);
  const SeqId b = cache.fork(a);
  const Tensor q = random_tensor(Shape{3, 4, 8}, 2);
  Tensor from_a = Tensor::zeros(q.shape());
  Tensor from_b = Tensor::zeros(q.shape());
  paged_attention(q, cache, a, 0, 7, 0.5f, from_a);
  paged_attention(q, cache, b, 0, 7, 0.5f, from_b);
  check_bitwise({from_b.f32(), 96}, {from_a.f32(), 96}, "fork reads its parent's keys");

  Tensor out = Tensor::zeros(q.shape());
  CHECK_THROWS_AS(paged_attention(q, cache, 99, 0, 0, 0.5f, out), std::out_of_range);
  CHECK_THROWS_AS(paged_attention(q, cache, a, 2, 0, 0.5f, out), std::out_of_range);
  CHECK_THROWS_AS(paged_attention(q, cache, a, -1, 0, 0.5f, out), std::out_of_range);
  CHECK_THROWS_AS(paged_attention(q, cache, a, 0, -1, 0.5f, out), std::invalid_argument);
  CHECK_THROWS_AS(paged_attention(q, cache, a, 0, 8, 0.5f, out), std::invalid_argument);
  Tensor out_wrong = Tensor::zeros(Shape{3, 4, 7});
  CHECK_THROWS_AS(paged_attention(q, cache, a, 0, 0, 0.5f, out_wrong), std::invalid_argument);
  const Tensor q_dim = random_tensor(Shape{3, 4, 7}, 3);
  CHECK_THROWS_AS(paged_attention(q_dim, cache, a, 0, 0, 0.5f, out_wrong), std::invalid_argument);
  const Tensor q_heads = random_tensor(Shape{3, 3, 8}, 4);
  Tensor out_heads = Tensor::zeros(Shape{3, 3, 8});
  CHECK_THROWS_AS(paged_attention(q_heads, cache, a, 0, 0, 0.5f, out_heads), std::invalid_argument);
  const Tensor q_bf16 = Tensor::zeros(Shape{3, 4, 8}, DType::BF16);
  CHECK_THROWS_AS(paged_attention(q_bf16, cache, a, 0, 0, 0.5f, out), std::invalid_argument);
  const Tensor q_strided = random_tensor(Shape{6, 4, 8}, 5).slice(1, 0, 2);
  Tensor out_strided = Tensor::zeros(Shape{6, 2, 8});
  CHECK_THROWS_AS(paged_attention(q_strided, cache, a, 0, 0, 0.5f, out_strided),
                  std::invalid_argument);
}

TEST_CASE("PagedKeys: blocks that follow each other in the pool are one run, cut by the range") {
  // A pool of 8 blocks of 4 slots of 6 floats (2 KV heads of 3); the keys
  // and values of KV head 1.
  constexpr std::int64_t kBs = 4;
  constexpr std::int64_t kSlot = 6;
  constexpr std::int64_t kBlock = kBs * kSlot;
  std::vector<float> k_pool(8 * kBlock);
  std::vector<float> v_pool(8 * kBlock);
  const auto keys_over = [&](std::span<const BlockId> table) {
    return paged_detail::PagedKeys{k_pool.data() + 3, v_pool.data() + 3, table, kBs, kSlot,
                                   kBlock};
  };
  // Run `count` keys from key `offset` of the range, starting at float `at`
  // of the layer, keys and values alike.
  const auto run = [](std::int64_t offset, std::int64_t at, std::int64_t count) {
    return Run{offset, at, kSlot, at, kSlot, count};
  };
  const auto check_runs = [&](std::span<const BlockId> table, std::int64_t begin, std::int64_t n,
                              const std::vector<Run>& expected) {
    CAPTURE(begin);
    CAPTURE(n);
    CHECK(describe(runs_of(keys_over(table), begin, n)) == describe(expected));
  };

  SUBCASE("contiguous: one run, whatever slot it starts and ends in") {
    const BlockId table[] = {3, 4, 5, 6};
    check_runs(table, 0, 16, {run(0, 3 * kBlock, 16)});
    check_runs(table, 2, 13, {run(0, 3 * kBlock + 2 * kSlot, 13)});
    check_runs(table, 4, 4, {run(0, 4 * kBlock, 4)});
  }
  SUBCASE("partly contiguous: a new run exactly where the table jumps") {
    const BlockId table[] = {2, 3, 4, 0, 6, 7, 5};
    check_runs(table, 0, 28,
               {run(0, 2 * kBlock, 12), run(12, 0, 4), run(16, 6 * kBlock, 8),
                run(24, 5 * kBlock, 4)});
    check_runs(table, 5, 20,
               {run(0, 3 * kBlock + kSlot, 7), run(7, 0, 4), run(11, 6 * kBlock, 8),
                run(19, 5 * kBlock, 1)});
    // Ending inside a stretch cuts its run there.
    check_runs(table, 13, 6, {run(0, kSlot, 3), run(3, 6 * kBlock, 3)});
    check_runs(table, 1, 6, {run(0, 2 * kBlock + kSlot, 6)});
  }
  SUBCASE("permuted: one run per block, descending neighbours included") {
    const BlockId descending[] = {7, 6, 5, 4};
    check_runs(descending, 0, 16,
               {run(0, 7 * kBlock, 4), run(4, 6 * kBlock, 4), run(8, 5 * kBlock, 4),
                run(12, 4 * kBlock, 4)});
    check_runs(descending, 1, 14,
               {run(0, 7 * kBlock + kSlot, 3), run(3, 6 * kBlock, 4), run(7, 5 * kBlock, 4),
                run(11, 4 * kBlock, 3)});
    // A gap of one block (1, 3) is a jump like any other.
    const BlockId shuffled[] = {5, 1, 3, 7};
    check_runs(shuffled, 2, 8,
               {run(0, 5 * kBlock + 2 * kSlot, 2), run(2, kBlock, 4), run(6, 3 * kBlock, 2)});
  }
}

TEST_CASE("PagedKeys: every key range of contiguous, partly and non-contiguous tables") {
  // Every [begin, begin + n) of a 13-block table, against the runs worked
  // out key by key: the longest runs the pool allows, no more. A prime pool
  // makes the strided layout step by 2, a gap of one block at every pair.
  constexpr std::int64_t kSlot = 6;
  constexpr std::int64_t kBlocks = 17;
  constexpr std::size_t kTable = 13;
  for (const std::int64_t bs : {1, 3, 4, 7}) {
    std::vector<float> k_pool(static_cast<std::size_t>(kBlocks * bs * kSlot));
    std::vector<float> v_pool(k_pool.size());
    for (const Layout& layout : block_layouts(kBlocks, 31 + static_cast<std::uint64_t>(bs))) {
      const std::string label = layout.name + ", block_size " + std::to_string(bs);
      const std::span<const BlockId> table(layout.order.data(), kTable);
      check_merges(table, layout.merges, label);
      const paged_detail::PagedKeys keys{k_pool.data(), v_pool.data(), table, bs, kSlot,
                                         bs * kSlot};
      const std::int64_t len = static_cast<std::int64_t>(kTable) * bs;
      std::int64_t mismatches = 0;
      for (std::int64_t begin = 0; begin < len; ++begin) {
        for (std::int64_t n = 1; begin + n <= len; ++n) {
          const std::vector<Run> got = runs_of(keys, begin, n);
          const std::vector<Run> want = maximal_runs(table, bs, kSlot, begin, n);
          // The layouts' extremes, said directly: a contiguous table is one
          // run, a table with no merges one run per block the range touches.
          const std::int64_t blocks_touched = (begin + n - 1) / bs - begin / bs + 1;
          bool shape_ok = true;
          if (layout.merges == Merges::kAll) shape_ok = got.size() == 1;
          if (layout.merges == Merges::kNone) {
            shape_ok = static_cast<std::int64_t>(got.size()) == blocks_touched;
          }
          if (got != want || !shape_ok) {
            if (mismatches++ == 0) {
              FAIL_CHECK(label << ": keys [" << begin << ", " << begin + n << "): got "
                               << describe(got) << "expected " << describe(want));
            }
          }
        }
      }
      CHECK_MESSAGE(mismatches == 0, label);
    }
  }
}

TEST_CASE("paged_attention over contiguous, partly and non-contiguous tables: the same bits") {
  struct Case {
    std::int64_t n_q_heads, n_kv_heads, head_dim;
  };
  // SmolLM2's GQA group of 3 over whole 32-float slices, and a group of 5
  // (two tiles) over a scalar tail.
  const Case cases[] = {{9, 3, 64}, {10, 2, 33}};
  // Into a third key block of the kernel (128), so merged runs start and
  // end at its boundaries too.
  constexpr std::int64_t kLen = 300;
  std::uint64_t seed = 700;
  for (const Case& c : cases) {
    // 5 does not divide 128: key blocks of the kernel begin inside cache
    // blocks. At 16, a key block spans 8 cache blocks.
    for (const std::int64_t bs : {1, 5, 16}) {
      const std::int64_t n_blocks = ceil_div(kLen, bs) + 3;
      for (const Layout& layout : block_layouts(n_blocks, ++seed)) {
        PagedKVCache cache(2, c.n_kv_heads, c.head_dim, bs, n_blocks);
        queue_free_list(cache, layout.order);
        const SeqId s = random_sequence(cache, kLen, ++seed);
        const std::span<const BlockId> table = cache.block_table(s);
        const std::string label = layout.name + ", q heads " + std::to_string(c.n_q_heads) +
                                  ", kv heads " + std::to_string(c.n_kv_heads) + ", head_dim " +
                                  std::to_string(c.head_dim) + ", block_size " +
                                  std::to_string(bs);
        // The table is the layout's: the test runs over what it says.
        REQUIRE(std::equal(table.begin(), table.end(), layout.order.begin()));
        check_merges(table, layout.merges, label);
        for (const std::int64_t n_tokens : {1, 7}) {
          const Tensor q = random_tensor(Shape{n_tokens, c.n_q_heads, c.head_dim}, ++seed);
          check_paged_attention(cache, s, q, kLen - n_tokens,
                                label + ", " + std::to_string(n_tokens) + " rows");
        }
      }
    }
  }
}

// ===========================================================================
// paged_attention: a property sweep
// ===========================================================================

namespace {

/// The block sizes the sweeps run: 1, small primes, and either side of the
/// attention kernel's 128-key block, so that cache blocks and key blocks
/// straddle each other every way, and one block larger than a key block.
constexpr std::int64_t kSweepBlockSizes[] = {1, 3, 7, 127, 128, 129, 200};

/// Random keys (scaled by 3, so that the softmax is peaked) and values for
/// positions [start, length(seq)) of every layer, written through k_slot /
/// v_slot as a pass writes them, then committed.
void write_random(PagedKVCache& cache, SeqId seq, std::int64_t start, std::mt19937_64& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  const std::int64_t slot = cache.n_kv_heads() * cache.head_dim();
  for (std::int64_t l = 0; l < cache.n_layers(); ++l) {
    for (std::int64_t pos = start; pos < cache.length(seq); ++pos) {
      float* k = cache.k_slot(seq, l, pos);
      float* v = cache.v_slot(seq, l, pos);
      for (std::int64_t e = 0; e < slot; ++e) {
        k[e] = 3.0f * dist(rng);
        v[e] = dist(rng);
      }
    }
  }
  cache.commit(seq);
}

/// Appends `n` random tokens at `start` (rewinding there first) and writes them.
void grow(PagedKVCache& cache, SeqId seq, std::int64_t start, std::int64_t n,
          std::mt19937_64& rng) {
  std::vector<std::int32_t> toks(static_cast<std::size_t>(n));
  for (std::int32_t& t : toks) t = static_cast<std::int32_t>(rng() % 100);
  cache.append(seq, start, toks);
  write_random(cache, seq, start, rng);
}

/// A sequence of `len` positions with random keys and values whose block
/// table is tangled every way a real cache tangles one: its blocks come off
/// a scrambled free list, in chunks of random size while a second sequence
/// takes blocks in between, with rewinds that release blocks to the back of
/// the free list to be taken again later. With `forked` it is a fork of
/// another such sequence, half as long: its first blocks are shared, and the
/// block holding the fork point was copied on write (unless the fork point
/// is a block boundary). Needs 3 * ceil(len / block_size) + 6 blocks.
SeqId tangled_sequence(PagedKVCache& cache, std::int64_t len, bool forked, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  scramble_free_list(cache, seed);
  const std::int64_t bs = cache.block_size();
  const SeqId noise = cache.create();
  std::int64_t noise_budget = len;
  const auto grow_to = [&](SeqId s, std::int64_t target) {
    while (cache.length(s) < target) {
      const std::int64_t at = cache.length(s);
      // A rewind of up to a block and a bit, now and then.
      const std::int64_t back =
          at > 0 && rng() % 4 == 0 ? 1 + static_cast<std::int64_t>(rng() % std::min<std::uint64_t>(
                                             static_cast<std::uint64_t>(at), bs + 2))
                                   : 0;
      const std::int64_t n = std::min<std::int64_t>(
          target - (at - back), 1 + static_cast<std::int64_t>(rng() % (2 * bs + 3)));
      grow(cache, s, at - back, n, rng);
      if (noise_budget > 0 && rng() % 2 == 0) {
        const std::int64_t m =
            std::min<std::int64_t>(noise_budget, 1 + static_cast<std::int64_t>(rng() % bs));
        grow(cache, noise, cache.length(noise), m, rng);
        noise_budget -= m;
      }
    }
  };
  SeqId seq = cache.create();
  if (forked) {
    grow_to(seq, std::max<std::int64_t>(1, len / 2));
    const SeqId child = cache.fork(seq);
    grow_to(child, len);
    seq = child;  // the parent stays, holding its references
  } else {
    grow_to(seq, len);
  }
  cache.erase(noise);  // its blocks go back to the free list, between seq's
  return seq;
}

}  // namespace

TEST_CASE("paged_attention sweep: block sizes 1 to 200, tangled tables, GQA 1 to 12, bit for bit") {
  // Every block size of kSweepBlockSizes against every GQA group size from
  // 1 to 12, at random lengths up to 420 keys (past three of the kernel's
  // key blocks) and start positions that mostly fall inside a cache block,
  // over the tangled block tables above: paged_attention must compute what
  // ops::attention computes on gather()'s copy, bit for bit, and so stay
  // within tol::kAttention of ref::attention.
  const std::int64_t head_dims[] = {4, 17, 32, 33, 64};
  std::mt19937_64 rng(4242);
  std::int64_t cases = 0, off_boundary = 0, tangled = 0, forks = 0;
  for (const std::int64_t bs : kSweepBlockSizes) {
    for (std::int64_t group = 1; group <= 12; ++group) {
      const std::int64_t n_kv_heads = 1 + static_cast<std::int64_t>(rng() % 3);
      const std::int64_t n_q_heads = group * n_kv_heads;
      const std::int64_t head_dim = head_dims[rng() % 5];
      const std::int64_t len = 1 + static_cast<std::int64_t>(rng() % 420);
      std::int64_t n_tokens = 1 + static_cast<std::int64_t>(rng() % std::min<std::int64_t>(len, 9));
      // One case in four may start on a block boundary; the rest are moved
      // off one when they land there.
      if (bs > 1 && (len - n_tokens) % bs == 0 && n_tokens < len && cases % 4 != 0) ++n_tokens;
      const std::int64_t start_pos = len - n_tokens;
      const bool forked = (group + bs) % 2 == 0;
      const std::string label = "block_size " + std::to_string(bs) + ", q heads " +
                                std::to_string(n_q_heads) + ", kv heads " +
                                std::to_string(n_kv_heads) + ", head_dim " +
                                std::to_string(head_dim) + ", length " + std::to_string(len) +
                                ", start_pos " + std::to_string(start_pos) +
                                (forked ? ", forked" : "");
      CAPTURE(label);

      PagedKVCache cache(2, n_kv_heads, head_dim, bs, 3 * ceil_div(len, bs) + 6);
      const SeqId s = tangled_sequence(cache, len, forked, rng());
      REQUIRE(cache.length(s) == len);
      const std::span<const BlockId> table = cache.block_table(s);
      for (std::size_t i = 1; i < table.size(); ++i) {
        if (table[i] < table[i - 1]) {
          ++tangled;
          break;
        }
      }
      ++cases;
      off_boundary += start_pos % bs != 0 ? 1 : 0;
      forks += forked ? 1 : 0;

      const Tensor q = random_tensor(Shape{n_tokens, n_q_heads, head_dim}, rng());
      const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
      const std::int64_t layer = static_cast<std::int64_t>(rng() % 2);
      Tensor k = Tensor::empty(Shape{len, n_kv_heads, head_dim});
      Tensor v = Tensor::empty(Shape{len, n_kv_heads, head_dim});
      cache.gather(s, layer, k, v);
      Tensor contiguous = Tensor::zeros(q.shape());
      ops::attention(q, k, v, start_pos, scale, contiguous);
      Tensor reference = Tensor::zeros(q.shape());
      ref::attention(q, k, v, start_pos, scale, reference);
      Tensor paged = Tensor::empty(q.shape());
      std::fill_n(paged.f32(), paged.numel(), std::numeric_limits<float>::quiet_NaN());
      paged_attention(q, cache, s, layer, start_pos, scale, paged);

      const std::span<const float> got(paged.f32(), static_cast<std::size_t>(paged.numel()));
      check_bitwise(got, {contiguous.f32(), got.size()}, label + ": paged vs ops::attention");
      assert_allclose(paged, reference, tol::kAttention, label + ": paged vs ref::attention");
    }
  }
  // The sweep reached what it is for.
  CHECK(cases == 7 * 12);
  CHECK(off_boundary >= cases / 2);
  CHECK(tangled >= cases / 2);
  CHECK(forks >= cases / 3);
}

// ===========================================================================
// Model passes through the paged cache: the tiny model
// ===========================================================================

namespace {

Model tiny_model(std::int64_t max_seq_len = 32) {
  const ModelConfig cfg = tiny_config();
  return Model(cfg, random_weights(cfg), max_seq_len);
}

/// Every hidden state of one pass, copied.
struct HookRecorder {
  std::vector<Tensor> states;
  Model::HiddenStateHook hook() {
    return [this](std::int64_t, const Tensor& hidden) {
      states.push_back(hidden.copy_contiguous());
    };
  }
};

void check_same_states(const HookRecorder& actual, const HookRecorder& expected,
                       const std::string& label) {
  REQUIRE(actual.states.size() == expected.states.size());
  for (std::size_t j = 0; j < actual.states.size(); ++j) {
    const Tensor& a = actual.states[j];
    const Tensor& e = expected.states[j];
    REQUIRE(a.shape() == e.shape());
    check_bitwise({a.f32(), static_cast<std::size_t>(a.numel())},
                  {e.f32(), static_cast<std::size_t>(e.numel())},
                  label + ": hidden state " + std::to_string(j));
  }
}

/// One pass: tokens at start_pos, and whether it asked for every row.
struct Pass {
  std::vector<std::int32_t> tokens;
  std::int64_t start_pos;
  bool all;
};

/// Runs `passes` on the model's own cache (from empty) and through `seq` of
/// `cache`, and checks every pass's logits, and the hidden states of the
/// first, bit for bit.
void check_paged_matches_own(Model& model, PagedKVCache& cache, SeqId seq,
                             const std::vector<Pass>& passes, const std::string& label) {
  model.reset();
  for (std::size_t i = 0; i < passes.size(); ++i) {
    const Pass& p = passes[i];
    HookRecorder own_states, paged_states;
    if (i == 0) model.set_hidden_state_hook(own_states.hook());
    const std::vector<float> own = copy_of(p.all ? model.forward_all(p.tokens, p.start_pos)
                                                 : model.forward(p.tokens, p.start_pos));
    const std::int64_t own_len = model.kv_cache().seq_len();
    if (i == 0) model.set_hidden_state_hook(paged_states.hook());
    const std::vector<float> paged =
        copy_of(p.all ? model.forward_all(cache, seq, p.tokens, p.start_pos)
                      : model.forward(cache, seq, p.tokens, p.start_pos));
    model.set_hidden_state_hook({});
    const std::string what = label + ", pass " + std::to_string(i) + " (" +
                             std::to_string(p.tokens.size()) + " tokens at " +
                             std::to_string(p.start_pos) + (p.all ? ", every row)" : ")");
    // The paged pass left the model's own cache where it was.
    CHECK(model.kv_cache().seq_len() == own_len);
    CHECK(cache.length(seq) == own_len);
    check_bitwise(paged, own, what + ": logits");
    if (i == 0) check_same_states(paged_states, own_states, what);
  }
}

}  // namespace

TEST_CASE("tiny model: paged passes give the own cache's logits and hidden states, bit for bit") {
  Model model = tiny_model();
  const ModelConfig& cfg = model.config();
  for (const std::int64_t bs : {1, 7, 16}) {
    for (const std::size_t prompt_len : {1u, 5u, 13u, 20u}) {
      const std::vector<std::int32_t> ids =
          random_ids(32, static_cast<std::int32_t>(cfg.vocab_size), 100 + prompt_len);
      std::vector<Pass> passes;
      const auto n = static_cast<std::int64_t>(prompt_len);
      passes.push_back({std::vector<std::int32_t>(ids.begin(), ids.begin() + n), 0, false});
      // Decode steps.
      for (std::int64_t pos = n; pos < n + 4; ++pos) {
        passes.push_back({{ids[static_cast<std::size_t>(pos)]}, pos, false});
      }
      // A verification-shaped pass of 4 tokens, then a rewind over 3 of
      // them (a rejected draft) with every row, then decode on.
      const std::int64_t at = n + 4;
      passes.push_back(
          {std::vector<std::int32_t>(ids.begin() + at, ids.begin() + at + 4), at, true});
      passes.push_back({{ids[3], ids[2]}, at + 1, true});
      passes.push_back({{ids[0]}, at + 3, false});
      PagedKVCache cache = PagedKVCache::for_model(cfg, bs, ceil_div(32, bs) + 1);
      const SeqId seq = cache.create();
      check_paged_matches_own(model, cache, seq, passes,
                              "block_size " + std::to_string(bs) + ", prompt " +
                                  std::to_string(prompt_len));
      CHECK(cache.stats().cow_copies == 0);
    }
  }
}

TEST_CASE("tiny model: contiguous, partly and non-contiguous tables give the own cache's bits") {
  // The previous case's passes on a fresh pool, whose tables are contiguous,
  // here over every layout of block_layouts(): a 13-token prefill, decode,
  // a verification-shaped pass, and a rewind with every row. A rewind hands
  // its blocks back to the end of the free list and takes the next ones in
  // the queue, so the tables mix the layout with a jump at the rewind.
  Model model = tiny_model();
  const ModelConfig& cfg = model.config();
  const std::vector<std::int32_t> ids =
      random_ids(32, static_cast<std::int32_t>(cfg.vocab_size), 41);
  constexpr std::int64_t kPrompt = 13;
  std::vector<Pass> passes;
  passes.push_back({std::vector<std::int32_t>(ids.begin(), ids.begin() + kPrompt), 0, false});
  for (std::int64_t pos = kPrompt; pos < kPrompt + 4; ++pos) {
    passes.push_back({{ids[static_cast<std::size_t>(pos)]}, pos, false});
  }
  constexpr std::int64_t kAt = kPrompt + 4;
  passes.push_back(
      {std::vector<std::int32_t>(ids.begin() + kAt, ids.begin() + kAt + 4), kAt, true});
  passes.push_back({{ids[3], ids[2]}, kAt + 1, true});
  passes.push_back({{ids[0]}, kAt + 3, false});

  std::uint64_t seed = 900;
  for (const std::int64_t bs : {1, 3, 7}) {
    const std::int64_t n_blocks = ceil_div(32, bs) + 3;
    for (const Layout& layout : block_layouts(n_blocks, ++seed)) {
      const std::string label = layout.name + ", block_size " + std::to_string(bs);
      PagedKVCache cache = PagedKVCache::for_model(cfg, bs, n_blocks);
      queue_free_list(cache, layout.order);
      const SeqId seq = cache.create();
      check_paged_matches_own(model, cache, seq, passes, label);
      // Positions [0, kAt + 1) were never rewound: their blocks are the
      // first of the layout, in its order.
      const std::span<const BlockId> table = cache.block_table(seq);
      const auto kept = static_cast<std::size_t>(ceil_div(kAt + 1, bs));
      REQUIRE(table.size() >= kept);
      CHECK_MESSAGE(std::equal(table.begin(), table.begin() + static_cast<std::ptrdiff_t>(kept),
                               layout.order.begin()),
                    label);
      CHECK(cache.stats().cow_copies == 0);
    }
  }
}

TEST_CASE("tiny model: past 512 positions, where attention splits rows, paging changes no bit") {
  // Attention computes a row of 512 keys or more in splits of 256 keys, and
  // spreads the splits over the threads when a pass has fewer (row pair, KV
  // head) units than threads: the tiny model's decode steps (2 units) from 3
  // threads on, its 4-row verification pass (2 row pairs: 4 units) from 5. Through the
  // model, the paged passes must still give the own cache's logits bit for
  // bit, and the logits must not depend on the thread count. Past the
  // 600-token prompt every row has three splits, the last one short.
  constexpr std::int64_t kPrompt = 600;
  constexpr std::int64_t kMaxLen = 640;
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = kMaxLen;
  Model model(cfg, random_weights(cfg), kMaxLen);
  const std::vector<std::int32_t> ids =
      random_ids(kPrompt + 8, static_cast<std::int32_t>(cfg.vocab_size), 41);
  const auto at = [&](std::int64_t i) { return ids.begin() + i; };
  std::vector<Pass> passes;
  passes.push_back({std::vector<std::int32_t>(at(0), at(kPrompt)), 0, false});
  for (std::int64_t pos = kPrompt; pos < kPrompt + 4; ++pos) {
    passes.push_back({{*at(pos)}, pos, false});
  }
  passes.push_back(
      {std::vector<std::int32_t>(at(kPrompt + 4), at(kPrompt + 8)), kPrompt + 4, true});
  passes.push_back({{ids[3], ids[2]}, kPrompt + 5, true});  // a rewind over a rejected draft
  passes.push_back({{ids[0]}, kPrompt + 7, false});

  // Under a sanitizer, one block size: a sanitized prefill is slow.
  const std::vector<std::int64_t> block_sizes =
      kSanitized ? std::vector<std::int64_t>{100} : std::vector<std::int64_t>{16, 100};
  std::vector<float> at_one_thread;  // the last pass's logits, own cache, 1 thread
  for (const int threads : {1, 4, 10}) {
    const ThreadCount thread_count(threads);
    for (const std::int64_t bs : block_sizes) {
      PagedKVCache cache = PagedKVCache::for_model(cfg, bs, ceil_div(kMaxLen, bs) + 1);
      scramble_free_list(cache, static_cast<std::uint64_t>(threads * 1000 + bs));
      const SeqId seq = cache.create();
      check_paged_matches_own(model, cache, seq, passes,
                              std::to_string(threads) + " threads, block_size " +
                                  std::to_string(bs));
    }
    model.reset();
    std::vector<float> last;
    for (const Pass& p : passes) {
      last = copy_of(p.all ? model.forward_all(p.tokens, p.start_pos)
                           : model.forward(p.tokens, p.start_pos));
    }
    if (threads == 1) {
      at_one_thread = last;
    } else {
      check_bitwise(last, at_one_thread,
                    std::to_string(threads) + " threads vs 1: the last pass's logits");
    }
  }
}

TEST_CASE("tiny model: two forks diverge after a shared prompt, each exactly its own run") {
  Model model = tiny_model();
  const ModelConfig& cfg = model.config();
  const std::vector<std::int32_t> prompt =
      random_ids(13, static_cast<std::int32_t>(cfg.vocab_size), 7);
  const std::vector<std::int32_t> tail_a = {1, 2, 3, 4, 5, 6};
  const std::vector<std::int32_t> tail_b = {9, 8, 7, 6, 5, 4};
  for (const std::int64_t bs : {1, 7, 16}) {
    CAPTURE(bs);
    PagedKVCache cache = PagedKVCache::for_model(cfg, bs, 2 * ceil_div(20, bs) + 2);
    const SeqId a = cache.create();
    model.forward(cache, a, prompt, 0);
    const SeqId b = cache.fork(a);
    // Interleaved, so each write lands while the other still shares.
    std::vector<std::vector<float>> got_a, got_b;
    for (std::size_t i = 0; i < tail_a.size(); ++i) {
      const auto pos = static_cast<std::int64_t>(prompt.size() + i);
      got_a.push_back(copy_of(model.forward(cache, a, std::span(&tail_a[i], 1), pos)));
      got_b.push_back(copy_of(model.forward(cache, b, std::span(&tail_b[i], 1), pos)));
    }
    // The shared tail block is copied once, by the first writer; a prompt
    // that ends on a block boundary shares no partial block at all.
    CHECK(cache.stats().cow_copies == (prompt.size() % static_cast<std::size_t>(bs) != 0 ? 1 : 0));
    // Full blocks of the prompt stay shared.
    if (static_cast<std::int64_t>(prompt.size()) >= bs) {
      CHECK(cache.block_table(a)[0] == cache.block_table(b)[0]);
    }

    for (const auto* run : {&got_a, &got_b}) {
      const std::vector<std::int32_t>& tail = run == &got_a ? tail_a : tail_b;
      model.reset();
      model.forward(prompt, 0);
      for (std::size_t i = 0; i < tail.size(); ++i) {
        const auto pos = static_cast<std::int64_t>(prompt.size() + i);
        const std::vector<float> own = copy_of(model.forward(std::span(&tail[i], 1), pos));
        const std::string name = run == &got_a ? "fork a" : "fork b";
        check_bitwise((*run)[i], own, name + " step " + std::to_string(i));
      }
    }
  }
}

TEST_CASE("tiny model: a prefix-cache hit reuses the blocks and changes no bit of the logits") {
  Model model = tiny_model();
  const ModelConfig& cfg = model.config();
  const auto vocab = static_cast<std::int32_t>(cfg.vocab_size);
  for (const std::int64_t bs : {1, 7, 16}) {
    // A prompt that ends inside a block, and one that ends on a boundary
    // (where the cap leaves the last cached block partly used, and copied).
    for (const std::int64_t p_len : {std::int64_t{20}, bs * std::max<std::int64_t>(1, 16 / bs)}) {
      CAPTURE(bs);
      CAPTURE(p_len);
      PagedKVCache cache = PagedKVCache::for_model(cfg, bs, 3 * ceil_div(32, bs), true);
      const std::vector<std::int32_t> p = random_ids(static_cast<std::size_t>(p_len), vocab, 11);
      const SeqId a = cache.create_with_prefix(p);
      REQUIRE(cache.length(a) == 0);
      model.forward(cache, a, p, 0);

      using Ids = std::vector<std::int32_t>;
      for (const Ids& extra : {Ids{}, Ids{3, 1, 4, 1, 5}}) {
        const std::vector<std::int32_t> prompt = concat(p, extra);
        const SeqId b = cache.create_with_prefix(prompt);
        const std::int64_t m = cache.length(b);
        const std::int64_t expected_m =
            std::min(p_len / bs * bs, static_cast<std::int64_t>(prompt.size()) - 1);
        CHECK(m == expected_m);
        for (std::int64_t i = 0; i < ceil_div(m, bs); ++i) {
          CHECK(cache.block_table(b)[static_cast<std::size_t>(i)] ==
                cache.block_table(a)[static_cast<std::size_t>(i)]);
        }
        const std::span<const std::int32_t> rest =
            std::span(prompt).subspan(static_cast<std::size_t>(m));
        const std::vector<float> hit = copy_of(model.forward(cache, b, rest, m));

        // The same passes on the model's own cache: a's prefill, then the
        // rest from m, over a's keys.
        model.reset();
        model.forward(p, 0);
        const std::vector<float> own = copy_of(model.forward(rest, m));
        check_bitwise(hit, own, "prefix hit, " + std::to_string(extra.size()) + " extra tokens");
        // And against a one-shot prefill of the whole prompt: only the
        // matmuls' reassociation between pass shapes.
        model.reset();
        const std::vector<float> oneshot = copy_of(model.forward(prompt, 0));
        assert_allclose(hit, oneshot, tol::kLogits, "prefix hit vs one-shot prefill");
        cache.erase(b);
      }
    }
  }
}

TEST_CASE("tiny model: a paged sequence outgrows max_seq_len, which bounds only one pass") {
  const ModelConfig cfg = tiny_config();
  Model narrow(cfg, random_weights(cfg), 4);
  Model wide(cfg, random_weights(cfg), cfg.max_position_embeddings);
  PagedKVCache cache = PagedKVCache::for_model(cfg, 7, 8);
  const SeqId s = cache.create();
  const std::vector<std::int32_t> ids =
      random_ids(32, static_cast<std::int32_t>(cfg.vocab_size), 3);
  for (std::int64_t pos = 0; pos < 32; pos += 4) {
    const std::span<const std::int32_t> chunk =
        std::span(ids).subspan(static_cast<std::size_t>(pos), 4);
    const std::vector<float> paged = copy_of(narrow.forward_all(cache, s, chunk, pos));
    const std::vector<float> own = copy_of(wide.forward_all(chunk, pos));
    check_bitwise(paged, own, "positions " + std::to_string(pos) + "..");
  }
  CHECK(cache.length(s) == 32);
  CHECK(narrow.kv_cache().seq_len() == 0);
}

TEST_CASE("tiny model: a pass may read its tokens from the cache it appends them to") {
  Model model = tiny_model();
  const ModelConfig& cfg = model.config();
  const std::vector<std::int32_t> ids =
      random_ids(10, static_cast<std::int32_t>(cfg.vocab_size), 5);
  PagedKVCache cache = PagedKVCache::for_model(cfg, 4, 8);
  const SeqId s = cache.create();
  model.forward(cache, s, ids, 0);
  // Positions 8..11 get tokens 6..9 again, read from the cache, which grows
  // past the storage the span points into.
  const std::vector<float> paged =
      copy_of(model.forward(cache, s, cache.tokens(s).subspan(6), 8));
  model.reset();
  model.forward(ids, 0);
  const std::vector<float> own = copy_of(model.forward(std::span(ids).subspan(6), 8));
  check_bitwise(paged, own, "a pass over the cache's own tokens");
  CHECK(cache.length(s) == 12);
}

TEST_CASE("tiny model: a pass that throws leaves the sequence at start_pos, and caches nothing") {
  // The hook throws after layer 0, so the pass has written layer 0's keys
  // and values at its positions and not layer 1's. Had the sequence kept
  // those positions, the next commit would cache the half-written block and
  // a prefix hit would hand it to another sequence.
  Model model = tiny_model();
  const ModelConfig& cfg = model.config();
  const std::vector<std::int32_t> ids = {5, 17, 3, 29, 13, 8, 21};
  const auto first = [&](std::size_t n) {
    return std::span<const std::int32_t>(ids).first(n);
  };
  const auto throw_after_layer_0 = [](std::int64_t index, const Tensor&) {
    if (index == 1) throw std::runtime_error("hook: stop after layer 0");
  };
  for (const std::int64_t bs : {1, 4, 7}) {
    for (const std::int64_t start : {std::int64_t{3}, std::int64_t{1}}) {
      CAPTURE(bs);
      CAPTURE(start);
      PagedKVCache cache = PagedKVCache::for_model(cfg, bs, 4 * ceil_div(8, bs), true);
      const SeqId a = cache.create();
      model.forward(cache, a, first(3), 0);
      // A pass at the end (start 3), and one that rewinds into it (start 1),
      // each of two tokens.
      model.set_hidden_state_hook(throw_after_layer_0);
      CHECK_THROWS_AS(model.forward(cache, a, std::span(ids).subspan(3, 2), start),
                      std::runtime_error);
      model.set_hidden_state_hook({});
      CHECK(cache.length(a) == start);
      CHECK(copy_of(cache.tokens(a)) == copy_of(first(static_cast<std::size_t>(start))));
      CHECK(static_cast<std::int64_t>(cache.block_table(a).size()) == ceil_div(start, bs));

      // The caller recomputes from where the sequence ends, as after any
      // rollback: the logits of the same passes on the model's own cache,
      // bit for bit.
      const std::int64_t at = cache.length(a);
      const std::vector<float> got_a = copy_of(model.forward(
          cache, a, std::span(ids).subspan(static_cast<std::size_t>(at), 6 - at), at));
      model.reset();
      model.forward(first(3), 0);
      const std::vector<float> own_a = copy_of(model.forward(
          std::span(ids).subspan(static_cast<std::size_t>(start), 6 - start), start));
      check_bitwise(got_a, own_a, "a, recomputed from where it ends");

      // Then a second sequence takes a's full blocks from the prefix cache.
      // Only after the pass at the end: after the rewind, the blocks the
      // first prefill cached for positions 1 and 2 are still in the cache
      // next to the recomputed ones, and a hit may take those instead.
      if (start != 3) continue;
      const SeqId b = cache.create_with_prefix(ids);
      const std::int64_t m = cache.length(b);
      CHECK(m == 6 / bs * bs);
      for (std::int64_t i = 0; i < ceil_div(m, bs); ++i) {
        CHECK(cache.block_table(b)[static_cast<std::size_t>(i)] ==
              cache.block_table(a)[static_cast<std::size_t>(i)]);
      }
      const std::vector<float> got_b =
          copy_of(model.forward(cache, b, std::span(ids).subspan(static_cast<std::size_t>(m)), m));
      const std::vector<float> own_b =
          copy_of(model.forward(std::span(ids).subspan(static_cast<std::size_t>(m)), m));
      check_bitwise(got_b, own_b, "b, on a's cached blocks");
    }
  }
}

TEST_CASE("tiny model: the paged passes check every argument before anything is written") {
  const ModelConfig cfg = tiny_config();
  Model model(cfg, random_weights(cfg), 8);
  PagedKVCache cache = PagedKVCache::for_model(cfg, 4, 3);
  const SeqId s = cache.create();
  const std::vector<std::int32_t> six = {1, 2, 3, 4, 5, 6};
  model.forward(cache, s, six, 0);
  const std::span<const float> live = model.forward(cache, s, std::span(six).first(1), 6);
  const std::vector<float> logits = copy_of(live);
  const Snapshot before = Snapshot::of(cache, {s});

  const std::int32_t ok = 1;
  const std::int32_t bad_id = 40;
  const std::vector<std::int32_t> nine(9, 1);
  const std::vector<std::int32_t> two = {1, 2};
  PagedKVCache wrong_layers(cfg.num_hidden_layers + 1, cfg.num_key_value_heads, cfg.head_dim, 4, 4);
  PagedKVCache wrong_heads(cfg.num_hidden_layers, cfg.num_key_value_heads + 1, cfg.head_dim, 4, 4);
  PagedKVCache wrong_dim(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim + 2, 4, 4);
  for (PagedKVCache* c : {&wrong_layers, &wrong_heads, &wrong_dim}) {
    const SeqId w = c->create();
    CHECK(contains(
        thrown<std::invalid_argument>([&] { model.forward(*c, w, std::span(&ok, 1), 0); }),
        "the cache is"));
    CHECK(c->length(w) == 0);
  }
  CHECK_THROWS_AS(model.forward(cache, s, std::span<const std::int32_t>(), 7),
                  std::invalid_argument);
  CHECK(contains(
      thrown<std::invalid_argument>([&] { model.forward(cache, s, std::span(&bad_id, 1), 7); }),
      "token id 40"));
  CHECK(contains(thrown<std::invalid_argument>([&] { model.forward(cache, s, nine, 0); }),
                 "max_seq_len"));
  CHECK(contains(thrown<std::out_of_range>([&] { model.forward(cache, 77, std::span(&ok, 1), 0); }),
                 "not a live sequence"));
  CHECK_THROWS_AS(model.forward(cache, s, std::span(&ok, 1), -1), std::invalid_argument);
  CHECK(contains(
      thrown<std::invalid_argument>([&] { model.forward(cache, s, std::span(&ok, 1), 8); }),
      "outside [0, 7]"));
  // The pool: 3 blocks of 4 hold 12 positions; 7 are used, so 6 more fail.
  const std::vector<std::int32_t> six_more(6, 1);
  CHECK(contains(thrown<std::runtime_error>([&] { model.forward(cache, s, six_more, 7); }),
                 "block(s) needed"));
  CHECK_THROWS_AS(model.forward_all(cache, s, six_more, 7), std::runtime_error);

  CHECK(Snapshot::of(cache, {s}) == before);
  check_bitwise(live, logits, "the last logits after rejected calls");

  // The position limit: 32 embeddings.
  Model wide(cfg, random_weights(cfg), 32);
  PagedKVCache roomy = PagedKVCache::for_model(cfg, 4, 16);
  const SeqId r = roomy.create();
  const std::vector<std::int32_t> thirty(30, 2);
  wide.forward(roomy, r, thirty, 0);
  CHECK(contains(thrown<std::invalid_argument>(
                     [&] { wide.forward(roomy, r, std::span(six).first(3), 30); }),
                 "32 positions"));
  CHECK_NOTHROW(wide.forward(roomy, r, two, 30));
  // forward_all's row limit.
  const std::vector<std::int32_t> many(33, 1);
  Model big(cfg, random_weights(cfg), 32);
  PagedKVCache c2 = PagedKVCache::for_model(cfg, 4, 16);
  CHECK(contains(thrown<std::invalid_argument>([&] { big.forward_all(c2, c2.create(), many, 0); }),
                 "kMaxForwardAllTokens"));
}

TEST_CASE("tiny model sweep: paged == own cache bit for bit, block sizes 1 to 200, GQA 1 to 12") {
  // For every GQA group size from 1 to 12 and every block size of
  // kSweepBlockSizes: a random run of passes to 200-300 positions (past two
  // of the kernel's key blocks) — prefills, decode steps, verification-shaped
  // passes of several rows, rewinds to a position inside a block, long
  // chunks — through one paged sequence and through the model's own cache,
  // every pass's logits compared bit for bit. The paged side is tangled as a
  // serving cache would be: a scrambled free list, a second sequence growing
  // between passes, a fork partway (the run carries on in the fork while the
  // parent keeps its references, so the next write copies the shared
  // block), and in half the runs prefix caching, under which a rewind can
  // land in a committed, cached block that the next pass must copy.
  std::mt19937_64 rng(777);
  std::int64_t copies_past_fork = 0;
  for (std::int64_t group = 1; group <= 12; ++group) {
    ModelConfig cfg = tiny_config();
    cfg.num_key_value_heads = 12 % group == 0 ? 12 / group : 1;
    cfg.num_attention_heads = group * cfg.num_key_value_heads;
    cfg.head_dim = group % 3 == 0 ? 36 : 4;  // 36: the kernel's 32-float slices and a tail
    cfg.max_position_embeddings = 320;
    const std::int64_t limit = cfg.max_position_embeddings;
    const auto vocab = static_cast<std::int32_t>(cfg.vocab_size);
    Model model(cfg, random_weights(cfg, 500 + static_cast<std::uint64_t>(group)), limit);

    for (const std::int64_t bs : kSweepBlockSizes) {
      const bool prefix_caching = (group + bs) % 2 == 1;
      const std::string label =
          "group " + std::to_string(group) + " (" + std::to_string(cfg.num_attention_heads) +
          " q heads, " + std::to_string(cfg.num_key_value_heads) + " kv heads, head_dim " +
          std::to_string(cfg.head_dim) + "), block_size " + std::to_string(bs) +
          (prefix_caching ? ", prefix caching" : "");
      CAPTURE(label);
      PagedKVCache cache =
          PagedKVCache::for_model(cfg, bs, 3 * ceil_div(limit, bs) + 6, prefix_caching);
      scramble_free_list(cache, rng());
      SeqId seq = cache.create();
      const SeqId noise = cache.create();
      model.reset();

      const std::int64_t target = 200 + static_cast<std::int64_t>(rng() % 100);
      const std::int64_t fork_at = 3 + static_cast<std::int64_t>(rng() % 10);
      std::vector<std::int32_t> expected_tokens;
      std::int64_t pos = 0;
      for (std::int64_t i = 0; pos < target; ++i) {
        std::int64_t start = pos;
        std::int64_t n = 1;
        bool all = rng() % 2 == 0;
        switch (pos == 0 ? 4 : rng() % 4) {
          case 0: break;  // a decode step
          case 1:         // a verification pass: the last token and drafts
            n = 2 + static_cast<std::int64_t>(rng() % 8);
            all = true;
            break;
          case 2: {  // a rewind past rejected drafts, then their replacements
            const std::int64_t r =
                1 + static_cast<std::int64_t>(rng() % std::min<std::uint64_t>(
                        static_cast<std::uint64_t>(pos), 5));
            start = pos - r;
            n = 1 + static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(r + 3));
            all = true;
            break;
          }
          case 3: n = 10 + static_cast<std::int64_t>(rng() % 22); break;
          default: n = 1 + static_cast<std::int64_t>(rng() % 40); break;  // the prefill
        }
        n = std::min(n, limit - start);
        if (n > Model::kMaxForwardAllTokens) all = false;
        const std::vector<std::int32_t> tokens =
            random_ids(static_cast<std::size_t>(n), vocab, rng());
        const std::vector<float> own =
            copy_of(all ? model.forward_all(tokens, start) : model.forward(tokens, start));
        const std::vector<float> paged = copy_of(all ? model.forward_all(cache, seq, tokens, start)
                                                     : model.forward(cache, seq, tokens, start));
        check_bitwise(paged, own,
                      label + ", pass " + std::to_string(i) + " (" + std::to_string(n) +
                          " tokens at " + std::to_string(start) + (all ? ", every row)" : ")"));
        REQUIRE(cache.length(seq) == model.kv_cache().seq_len());
        expected_tokens.resize(static_cast<std::size_t>(start));
        expected_tokens.insert(expected_tokens.end(), tokens.begin(), tokens.end());
        pos = start + n;

        // Tangle the table: blocks for another sequence in between.
        if (rng() % 2 == 0 && cache.length(noise) < limit) {
          const std::int64_t m = std::min<std::int64_t>(
              limit - cache.length(noise), 1 + static_cast<std::int64_t>(rng() % bs));
          cache.append(noise, cache.length(noise),
                       random_ids(static_cast<std::size_t>(m), vocab, rng()));
        }
        if (i == fork_at) seq = cache.fork(seq);  // the parent keeps its references
      }
      CHECK(copy_of(cache.tokens(seq)) == expected_tokens);
      // The fork accounts for at most one copy; any more came from a rewind
      // into a shared or cached block.
      if (prefix_caching) {
        copies_past_fork += std::max<std::int64_t>(0, cache.stats().cow_copies - 1);
      }
    }
  }
  // The sweep reached the copy after a rewind into a committed block.
  CHECK(copies_past_fork > 0);
}

// ===========================================================================
// SmolLM2-135M through the paged cache
// ===========================================================================

namespace {

const char* const kModel = "SmolLM2-135M";
constexpr std::int64_t kGenerate = 64;

/// Records a skip, naming the files, if the checkpoint is not there.
bool skip_without_checkpoint() {
  std::string missing;
  for (const char* name : {"config.json", "model.safetensors"}) {
    const fs::path file = models_dir() / kModel / name;
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) {
      if (!missing.empty()) missing += ", ";
      missing += file.string();
    }
  }
  if (missing.empty()) return false;
  const std::string reason =
      "missing model file: " + missing + " — run `python oracle/generate.py` to download it";
  note_skip(reason);
  MESSAGE("SKIP: " << reason);
  return true;
}

const ModelConfig& smollm2_config() {
  static const ModelConfig cfg = ModelConfig::from_json_file(models_dir() / kModel / "config.json");
  return cfg;
}

const Weights& smollm2_weights() {
  static const Weights weights = load_checkpoint(models_dir() / kModel);
  return weights;
}

std::string prompt_file(int p, const std::string& what) {
  return "model/p" + std::to_string(p) + "_" + what + ".npy";
}

std::int32_t argmax_of(std::span<const float> logits) {
  const Tensor row = Tensor::wrap(const_cast<float*>(logits.data()),
                                  Shape{static_cast<std::int64_t>(logits.size())});
  return ops::argmax(row);
}

}  // namespace

TEST_CASE("SmolLM2: greedy through the paged cache gives torch's ids and the own cache's logits") {
  if (skip_without_checkpoint()) return;
  const ThreadCount threads(2);
  // Sanitized builds: the longest prompt, fewer tokens.
  const std::vector<int> prompts = kSanitized ? std::vector<int>{2} : std::vector<int>{0, 1, 2};
  const std::int64_t n_tokens = kSanitized ? 12 : kGenerate;
  Model model(smollm2_config(), smollm2_weights(), 128);
  for (const int p : prompts) {
    MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(p, "input_ids"), prompt_file(p, "greedy_ids")});
    const std::vector<std::int32_t> ids =
        oracle_npy(prompt_file(p, "input_ids")).as_i32_narrowing();
    std::vector<std::int32_t> expected =
        oracle_npy(prompt_file(p, "greedy_ids")).as_i32_narrowing();
    REQUIRE(static_cast<std::int64_t>(expected.size()) == kGenerate);
    expected.resize(static_cast<std::size_t>(n_tokens));
    // Block size 16 on every prompt, the whole generation; 7 and 1 on the
    // last one, for 16 tokens.
    const std::vector<std::int64_t> sizes =
        p == prompts.back() ? std::vector<std::int64_t>{16, 7, 1} : std::vector<std::int64_t>{16};
    for (const std::int64_t bs : sizes) {
      const std::int64_t steps = bs == 16 ? n_tokens : std::min<std::int64_t>(n_tokens, 16);
      const std::string label = "p" + std::to_string(p) + ", block_size " + std::to_string(bs);
      PagedKVCache cache = PagedKVCache::for_model(smollm2_config(), bs, ceil_div(128, bs));
      const SeqId seq = cache.create();
      model.reset();
      std::vector<float> own = copy_of(model.forward(ids, 0));
      std::vector<float> paged = copy_of(model.forward(cache, seq, ids, 0));
      std::vector<std::int32_t> got;
      for (std::int64_t i = 0; i < steps; ++i) {
        check_bitwise(paged, own, label + ", step " + std::to_string(i));
        const std::int32_t next = argmax_of(paged);
        got.push_back(next);
        if (i + 1 == steps) break;
        const std::int64_t pos = cache.length(seq);
        own = copy_of(model.forward(std::span(&next, 1), pos));
        paged = copy_of(model.forward(cache, seq, std::span(&next, 1), pos));
      }
      assert_equal(got, std::span(expected).first(static_cast<std::size_t>(steps)),
                   label + ": greedy ids through the paged cache");
    }
  }
}

TEST_CASE("SmolLM2: two forks after a shared prompt, and a prefix-cache hit, change no bit") {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(2, "input_ids")});
  const ThreadCount threads(2);
  const std::vector<std::int32_t> prompt =
      oracle_npy(prompt_file(2, "input_ids")).as_i32_narrowing();
  const auto n = static_cast<std::int64_t>(prompt.size());
  const std::int64_t steps = kSanitized ? 3 : 8;
  Model model(smollm2_config(), smollm2_weights(), 64);
  PagedKVCache cache = PagedKVCache::for_model(smollm2_config(), 16, 16, true);

  // a continues greedily; b is forced onto a's runner-up first, then greedy.
  const SeqId a = cache.create_with_prefix(prompt);
  const std::vector<float> first = copy_of(model.forward(cache, a, prompt, 0));
  const SeqId b = cache.fork(a);
  std::vector<float> runner = first;
  runner[static_cast<std::size_t>(argmax_of(first))] = -std::numeric_limits<float>::infinity();
  std::int32_t next_a = argmax_of(first);
  std::int32_t next_b = argmax_of(runner);
  std::vector<std::int32_t> toks_a, toks_b;
  std::vector<std::vector<float>> logits_a, logits_b;
  for (std::int64_t i = 0; i < steps; ++i) {
    toks_a.push_back(next_a);
    toks_b.push_back(next_b);
    logits_a.push_back(copy_of(model.forward(cache, a, std::span(&next_a, 1), n + i)));
    logits_b.push_back(copy_of(model.forward(cache, b, std::span(&next_b, 1), n + i)));
    next_a = argmax_of(logits_a.back());
    next_b = argmax_of(logits_b.back());
  }
  CHECK(cache.stats().cow_copies == 1);  // 15 tokens: one shared partial block

  for (const bool is_a : {true, false}) {
    const std::vector<std::int32_t>& toks = is_a ? toks_a : toks_b;
    model.reset();
    model.forward(prompt, 0);
    for (std::int64_t i = 0; i < steps; ++i) {
      const std::vector<float> own =
          copy_of(model.forward(std::span(&toks[static_cast<std::size_t>(i)], 1), n + i));
      check_bitwise((is_a ? logits_a : logits_b)[static_cast<std::size_t>(i)], own,
                    std::string(is_a ? "fork a" : "fork b") + " step " + std::to_string(i));
    }
  }

  // a's prompt plus its continuation, as a new request: the prompt's one
  // full block (16 of its 15 + 8 tokens) comes from the cache.
  const std::vector<std::int32_t> request = concat(prompt, toks_a);
  const SeqId c = cache.create_with_prefix(request);
  const std::int64_t m = cache.length(c);
  CHECK(m == 16);
  CHECK(cache.block_table(c)[0] == cache.block_table(a)[0]);
  const std::vector<float> hit =
      copy_of(model.forward(cache, c, std::span(request).subspan(16), 16));
  // The same passes on the own cache: a's prefill and first decode step
  // computed positions [0, 16); the rest runs from 16.
  model.reset();
  model.forward(prompt, 0);
  model.forward(std::span(toks_a).first(1), n);
  const std::vector<float> own = copy_of(model.forward(std::span(request).subspan(16), 16));
  check_bitwise(hit, own, "prefix-cache hit");
}
