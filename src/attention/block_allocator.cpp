// BlockAllocator — owned by the paged-KV workflow.
//
// Reference counts plus a FIFO free list (paged_kv_cache.h). The free list is
// intrusive and doubly linked: prev/next arrays indexed by block id, with -1
// for "none". A block is on the list exactly when its refcount is 0, so
// allocate() (pop the front), acquire() (unlink one block from anywhere in
// the queue) and release() (push to the back) are all O(1), and nothing is
// allocated after construction.

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "minillm/paged_kv_cache.h"

namespace minillm {
namespace {

constexpr BlockId kNone = -1;

[[noreturn]] void out_of_range(const std::string& message) {
  throw std::out_of_range("BlockAllocator: " + message);
}

[[noreturn]] void misuse(const std::string& message) {
  throw std::logic_error("BlockAllocator: " + message);
}

}  // namespace

struct BlockAllocator::Impl {
  std::int64_t n_blocks = 0;
  std::int64_t n_free = 0;
  std::vector<std::int32_t> refs;  ///< [n_blocks]
  std::vector<BlockId> prev;       ///< [n_blocks] free-list links, kNone at the ends
  std::vector<BlockId> next;       ///< [n_blocks]
  BlockId head = kNone;            ///< free longest: the next allocate()
  BlockId tail = kNone;            ///< freed last

  void check_id(BlockId id, const char* fn) const {
    if (id < 0 || id >= n_blocks) {
      out_of_range(std::string(fn) + ": block " + std::to_string(id) + " outside [0, " +
                   std::to_string(n_blocks) + ")");
    }
  }

  void unlink(BlockId id) {
    const BlockId p = prev[static_cast<std::size_t>(id)];
    const BlockId n = next[static_cast<std::size_t>(id)];
    (p == kNone ? head : next[static_cast<std::size_t>(p)]) = n;
    (n == kNone ? tail : prev[static_cast<std::size_t>(n)]) = p;
    prev[static_cast<std::size_t>(id)] = kNone;
    next[static_cast<std::size_t>(id)] = kNone;
    --n_free;
  }

  void push_back(BlockId id) {
    prev[static_cast<std::size_t>(id)] = tail;
    next[static_cast<std::size_t>(id)] = kNone;
    (tail == kNone ? head : next[static_cast<std::size_t>(tail)]) = id;
    tail = id;
    ++n_free;
  }
};

BlockAllocator::BlockAllocator() : impl_(std::make_unique<Impl>()) {}

BlockAllocator::BlockAllocator(std::int64_t n_blocks) : impl_(std::make_unique<Impl>()) {
  if (n_blocks <= 0 || n_blocks > std::numeric_limits<BlockId>::max()) {
    throw std::invalid_argument("BlockAllocator: n_blocks must be in [1, " +
                                std::to_string(std::numeric_limits<BlockId>::max()) + "], got " +
                                std::to_string(n_blocks));
  }
  Impl& a = *impl_;
  const auto n = static_cast<std::size_t>(n_blocks);
  a.n_blocks = n_blocks;
  a.refs.assign(n, 0);
  a.prev.assign(n, kNone);
  a.next.assign(n, kNone);
  // Every block free, queued in ascending id order.
  for (BlockId id = 0; id < n_blocks; ++id) a.push_back(id);
}

BlockAllocator::~BlockAllocator() = default;
BlockAllocator::BlockAllocator(BlockAllocator&&) noexcept = default;
BlockAllocator& BlockAllocator::operator=(BlockAllocator&&) noexcept = default;

std::int64_t BlockAllocator::n_blocks() const { return impl_->n_blocks; }

std::int64_t BlockAllocator::free_blocks() const { return impl_->n_free; }

std::int64_t BlockAllocator::used_blocks() const { return impl_->n_blocks - impl_->n_free; }

BlockId BlockAllocator::allocate() {
  Impl& a = *impl_;
  if (a.head == kNone) {
    throw std::runtime_error("BlockAllocator: allocate: all " + std::to_string(a.n_blocks) +
                             " blocks are in use");
  }
  const BlockId id = a.head;
  a.unlink(id);
  a.refs[static_cast<std::size_t>(id)] = 1;
  return id;
}

void BlockAllocator::acquire(BlockId id) {
  Impl& a = *impl_;
  a.check_id(id, "acquire");
  std::int32_t& refs = a.refs[static_cast<std::size_t>(id)];
  if (refs != 0) {
    misuse("acquire: block " + std::to_string(id) + " is not free (refcount " +
           std::to_string(refs) + ")");
  }
  a.unlink(id);
  refs = 1;
}

void BlockAllocator::retain(BlockId id) {
  Impl& a = *impl_;
  a.check_id(id, "retain");
  std::int32_t& refs = a.refs[static_cast<std::size_t>(id)];
  if (refs == 0) misuse("retain: block " + std::to_string(id) + " is free");
  if (refs == std::numeric_limits<std::int32_t>::max()) {
    misuse("retain: block " + std::to_string(id) + "'s refcount would overflow");
  }
  ++refs;
}

bool BlockAllocator::release(BlockId id) {
  Impl& a = *impl_;
  a.check_id(id, "release");
  std::int32_t& refs = a.refs[static_cast<std::size_t>(id)];
  if (refs == 0) misuse("release: block " + std::to_string(id) + " is already free");
  if (--refs > 0) return false;
  a.push_back(id);
  return true;
}

std::int32_t BlockAllocator::refcount(BlockId id) const {
  impl_->check_id(id, "refcount");
  return impl_->refs[static_cast<std::size_t>(id)];
}

}  // namespace minillm
