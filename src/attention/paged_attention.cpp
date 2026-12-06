// paged_attention — owned by the paged-KV workflow.
//
// ops::attention reading keys and values through a block table
// (paged_kv_cache.h). The plan: share attention.cpp's online-softmax kernel,
// fed one block's contiguous run of keys at a time instead of one
// [n_kv, n_kv_heads, head_dim] view, so the paged read costs no copy.

#include <cstdint>
#include <stdexcept>

#include "minillm/paged_kv_cache.h"

namespace minillm {

void paged_attention(const Tensor&, const PagedKVCache&, SeqId, std::int64_t, std::int64_t, float,
                     Tensor&) {
  throw std::logic_error("not implemented: paged_attention (paged KV workflow)");
}

}  // namespace minillm
