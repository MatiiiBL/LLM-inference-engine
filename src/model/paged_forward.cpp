// Model's PagedKVCache overloads — owned by the paged-KV workflow.
//
// The plan (design/spec-decoding-and-paged-kv.md §3.6): check the arguments
// as model.h documents, cache.append(seq, start_pos, tokens), then
// Impl::run() with a KvBackend whose new_rows() hands back the arena's
// staging tensors and whose attend() copies them into the sequence's slots
// (k_slot/v_slot) and calls paged_attention; finally cache.commit(seq). The
// layer loop itself is model.cpp's, shared through model_impl.h.

#include <cstdint>
#include <span>
#include <stdexcept>

#include "minillm/model.h"
#include "minillm/paged_kv_cache.h"
#include "model_impl.h"

namespace minillm {

std::span<const float> Model::forward(PagedKVCache&, SeqId, std::span<const std::int32_t>,
                                      std::int64_t) {
  throw std::logic_error("not implemented: Model::forward(PagedKVCache&, ...) (paged KV workflow)");
}

std::span<const float> Model::forward_all(PagedKVCache&, SeqId, std::span<const std::int32_t>,
                                          std::int64_t) {
  throw std::logic_error(
      "not implemented: Model::forward_all(PagedKVCache&, ...) (paged KV workflow)");
}

}  // namespace minillm
