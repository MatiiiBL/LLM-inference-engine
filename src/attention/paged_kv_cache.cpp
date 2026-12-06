// PagedKVCache — owned by the paged-KV workflow.
//
// Block tables over one K and one V pool, [n_layers, n_blocks, block_size,
// n_kv_heads, head_dim] each, with reference-counted sharing, copy-on-write
// and optional prefix caching (paged_kv_cache.h, and
// design/spec-decoding-and-paged-kv.md §3 for the plan and the invariants).

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>

#include "minillm/paged_kv_cache.h"

namespace minillm {
namespace {

[[noreturn]] void not_implemented(const char* name) {
  throw std::logic_error(std::string("not implemented: ") + name + " (paged KV workflow)");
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

struct PagedKVCache::Impl {};

PagedKVCache::PagedKVCache() = default;

PagedKVCache::PagedKVCache(std::int64_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t,
                           bool) {
  not_implemented("PagedKVCache");
}

PagedKVCache PagedKVCache::for_model(const ModelConfig& cfg, std::int64_t block_size,
                                     std::int64_t n_blocks, bool prefix_caching) {
  return PagedKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, block_size,
                      n_blocks, prefix_caching);
}

PagedKVCache::~PagedKVCache() = default;
PagedKVCache::PagedKVCache(PagedKVCache&&) noexcept = default;
PagedKVCache& PagedKVCache::operator=(PagedKVCache&&) noexcept = default;

std::int64_t PagedKVCache::n_layers() const {
  not_implemented("PagedKVCache::n_layers");
}

std::int64_t PagedKVCache::n_kv_heads() const {
  not_implemented("PagedKVCache::n_kv_heads");
}

std::int64_t PagedKVCache::head_dim() const {
  not_implemented("PagedKVCache::head_dim");
}

std::int64_t PagedKVCache::block_size() const {
  not_implemented("PagedKVCache::block_size");
}

std::int64_t PagedKVCache::n_blocks() const {
  not_implemented("PagedKVCache::n_blocks");
}

bool PagedKVCache::prefix_caching() const {
  not_implemented("PagedKVCache::prefix_caching");
}

std::int64_t PagedKVCache::free_blocks() const {
  not_implemented("PagedKVCache::free_blocks");
}

SeqId PagedKVCache::create() {
  not_implemented("PagedKVCache::create");
}

SeqId PagedKVCache::create_with_prefix(std::span<const std::int32_t>) {
  not_implemented("PagedKVCache::create_with_prefix");
}

SeqId PagedKVCache::fork(SeqId) {
  not_implemented("PagedKVCache::fork");
}

void PagedKVCache::erase(SeqId) {
  not_implemented("PagedKVCache::erase");
}

bool PagedKVCache::contains(SeqId) const {
  not_implemented("PagedKVCache::contains");
}

std::int64_t PagedKVCache::length(SeqId) const {
  not_implemented("PagedKVCache::length");
}

std::span<const std::int32_t> PagedKVCache::tokens(SeqId) const {
  not_implemented("PagedKVCache::tokens");
}

std::span<const BlockId> PagedKVCache::block_table(SeqId) const {
  not_implemented("PagedKVCache::block_table");
}

std::int64_t PagedKVCache::blocks_needed(SeqId, std::int64_t, std::int64_t) const {
  not_implemented("PagedKVCache::blocks_needed");
}

void PagedKVCache::append(SeqId, std::int64_t, std::span<const std::int32_t>) {
  not_implemented("PagedKVCache::append");
}

void PagedKVCache::commit(SeqId) {
  not_implemented("PagedKVCache::commit");
}

void PagedKVCache::truncate(SeqId, std::int64_t) {
  not_implemented("PagedKVCache::truncate");
}

float* PagedKVCache::k_slot(SeqId, std::int64_t, std::int64_t) {
  not_implemented("PagedKVCache::k_slot");
}

float* PagedKVCache::v_slot(SeqId, std::int64_t, std::int64_t) {
  not_implemented("PagedKVCache::v_slot");
}

Tensor PagedKVCache::k_block(std::int64_t, BlockId) const {
  not_implemented("PagedKVCache::k_block");
}

Tensor PagedKVCache::v_block(std::int64_t, BlockId) const {
  not_implemented("PagedKVCache::v_block");
}

void PagedKVCache::gather(SeqId, std::int64_t, Tensor&, Tensor&) const {
  not_implemented("PagedKVCache::gather");
}

PagedKVCacheStats PagedKVCache::stats() const {
  not_implemented("PagedKVCache::stats");
}

const BlockAllocator& PagedKVCache::allocator() const {
  not_implemented("PagedKVCache::allocator");
}

}  // namespace minillm
