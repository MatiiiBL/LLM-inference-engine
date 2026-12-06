// BlockAllocator — owned by the paged-KV workflow.
//
// Reference counts plus a FIFO free list (paged_kv_cache.h). The plan: an
// intrusive doubly linked list over block ids (prev/next arrays) so that
// allocate(), acquire() of a block in the middle of the queue, and release()
// are all O(1).

#include <cstdint>
#include <memory>
#include <stdexcept>

#include "minillm/paged_kv_cache.h"

namespace minillm {

struct BlockAllocator::Impl {};

BlockAllocator::BlockAllocator() = default;

BlockAllocator::BlockAllocator(std::int64_t) {
  throw std::logic_error("not implemented: BlockAllocator (paged KV workflow)");
}

BlockAllocator::~BlockAllocator() = default;
BlockAllocator::BlockAllocator(BlockAllocator&&) noexcept = default;
BlockAllocator& BlockAllocator::operator=(BlockAllocator&&) noexcept = default;

std::int64_t BlockAllocator::n_blocks() const {
  throw std::logic_error("not implemented: BlockAllocator::n_blocks (paged KV workflow)");
}

std::int64_t BlockAllocator::free_blocks() const {
  throw std::logic_error("not implemented: BlockAllocator::free_blocks (paged KV workflow)");
}

std::int64_t BlockAllocator::used_blocks() const {
  throw std::logic_error("not implemented: BlockAllocator::used_blocks (paged KV workflow)");
}

BlockId BlockAllocator::allocate() {
  throw std::logic_error("not implemented: BlockAllocator::allocate (paged KV workflow)");
}

void BlockAllocator::acquire(BlockId) {
  throw std::logic_error("not implemented: BlockAllocator::acquire (paged KV workflow)");
}

void BlockAllocator::retain(BlockId) {
  throw std::logic_error("not implemented: BlockAllocator::retain (paged KV workflow)");
}

bool BlockAllocator::release(BlockId) {
  throw std::logic_error("not implemented: BlockAllocator::release (paged KV workflow)");
}

std::int32_t BlockAllocator::refcount(BlockId) const {
  throw std::logic_error("not implemented: BlockAllocator::refcount (paged KV workflow)");
}

}  // namespace minillm
