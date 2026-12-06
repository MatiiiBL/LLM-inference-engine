// paged_attention — owned by the paged-KV workflow.
//
// ops::attention reading keys and values through a block table
// (paged_kv_cache.h). It is ops::attention's kernel (attention_kernel.h)
// with a different key source: where a contiguous view hands the kernel one
// run of keys per block of kKeyBlock keys, PagedKeys (paged_keys.h) hands it
// one run per stretch of that block whose keys sit in cache blocks that
// follow each other in the pool, read in place. Nothing is copied, and since
// the kernel sums every score and every output element over the same keys in
// the same order whatever the runs are, the result is bit for bit
// ops::attention's on gather()'s copy, at any thread count.
//
// The cost of reading in place is one call into the slice kernels per run
// instead of one per kKeyBlock keys, which reloads the tile's query slices
// (or output slices) wherever the block table jumps in the pool. A sequence
// whose blocks are in ascending order, as a fresh pool hands them out, pays
// nothing; one whose table is scattered pays at every cache block boundary:
// nothing for blocks of 128 keys or more, little at 16, and a slowdown only
// for tiny blocks. minillm_bench_paged measures it against the model's own
// cache.

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "attention_kernel.h"
#include "minillm/paged_kv_cache.h"
#include "paged_keys.h"

namespace minillm {
namespace {

using paged_detail::PagedKeys;

[[noreturn]] void fail(const std::string& message) {
  throw std::invalid_argument("paged_attention: " + message);
}

}  // namespace

void paged_attention(const Tensor& q, const PagedKVCache& cache, SeqId seq, std::int64_t layer,
                     std::int64_t start_pos, float scale, Tensor& out) {
  // The sequence and the layer first: both are std::out_of_range.
  const std::int64_t len = cache.length(seq);
  if (layer < 0 || layer >= cache.n_layers()) {
    throw std::out_of_range("paged_attention: layer " + std::to_string(layer) + " outside [0, " +
                            std::to_string(cache.n_layers()) + ")");
  }

  // Then ops::attention's checks, with the cache standing in for k and v.
  const Tensor& out_view = out;
  for (const Tensor* t : {&q, &out_view}) {
    const char* name = t == &q ? "q" : "out";
    if (t->dtype() != DType::F32) fail(std::string(name) + " must be f32, got " + t->to_string());
    if (t->ndim() != 3) fail(std::string(name) + " must have rank 3, got " + t->to_string());
    if (!t->is_contiguous()) fail(std::string(name) + " must be contiguous, got " + t->to_string());
  }
  if (q.shape() != out.shape()) {
    fail("q is " + q.shape().to_string() + " but out is " + out.shape().to_string());
  }
  const std::int64_t n_tokens = q.shape()[0];
  const std::int64_t n_q_heads = q.shape()[1];
  const std::int64_t head_dim = q.shape()[2];
  const std::int64_t n_kv_heads = cache.n_kv_heads();
  if (head_dim != cache.head_dim()) {
    fail("q head_dim is " + std::to_string(head_dim) + " but the cache's is " +
         std::to_string(cache.head_dim()));
  }
  if (n_q_heads % n_kv_heads != 0) {
    fail("n_q_heads " + std::to_string(n_q_heads) +
         " is not a multiple of the cache's n_kv_heads " + std::to_string(n_kv_heads));
  }
  if (start_pos < 0) fail("start_pos must be >= 0, got " + std::to_string(start_pos));
  // Written as a subtraction so a huge start_pos cannot overflow.
  if (start_pos > len - n_tokens) {
    fail("sequence " + std::to_string(seq) + " holds " + std::to_string(len) +
         " positions but the pass needs " + std::to_string(start_pos) + " + " +
         std::to_string(n_tokens));
  }
  if (n_tokens == 0) return;

  // Block 0 of the layer anchors the pool: the header fixes the layout as
  // [n_layers, n_blocks, block_size, n_kv_heads, head_dim].
  const float* k_layer = cache.k_block(layer, 0).f32();
  const float* v_layer = cache.v_block(layer, 0).f32();
  const std::span<const BlockId> table = cache.block_table(seq);
  const std::int64_t block_size = cache.block_size();
  const std::int64_t slot_floats = n_kv_heads * head_dim;
  const std::int64_t block_floats = block_size * slot_floats;

  attention_detail::run(q.f32(), out.f32(), n_tokens, n_q_heads, n_kv_heads, head_dim, start_pos,
                        scale, [&](std::int64_t g) {
                          return PagedKeys{k_layer + g * head_dim, v_layer + g * head_dim, table,
                                           block_size, slot_floats, block_floats};
                        });
}

}  // namespace minillm
