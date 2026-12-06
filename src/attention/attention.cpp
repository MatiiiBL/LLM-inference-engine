// ops::attention — owned by workflow 06.
//
// Causal grouped-query attention in one pass over the keys, with an online
// softmax. The kernel itself — key blocks, GQA tiles, registers, f32x4
// arithmetic, the thread split — is in attention_kernel.h, which
// paged_attention.cpp shares: this file validates a call and hands the
// kernel the K/V views, one strided run of keys per KV head.
//
// Causality is the loop bound, exactly as in the reference: query row t reads
// keys [0, start_pos + t] and nothing past them.
//
// The signature takes K/V as tensor views rather than a KVCache on purpose
// (see docs/ARCHITECTURE.md §3): it keeps the reference independent of the
// cache implementation and lets tests feed K/V straight from .npy files.

#include <cstdint>
#include <stdexcept>
#include <string>

#include "attention_kernel.h"
#include "minillm/ops.h"

namespace minillm::ops {
namespace {

[[noreturn]] void fail(const std::string& message) {
  throw std::invalid_argument("ops::attention: " + message);
}

void require_f32_rank3(const char* name, const Tensor& t) {
  if (t.dtype() != DType::F32) fail(std::string(name) + " must be f32, got " + t.to_string());
  if (t.ndim() != 3) fail(std::string(name) + " must have rank 3, got " + t.to_string());
}

/// The reference's checks, so a bad call throws std::invalid_argument
/// whichever implementation it reaches.
void validate(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
              std::int64_t start_pos, const Tensor& out) {
  require_f32_rank3("q", q);
  if (!q.is_contiguous()) fail("q must be contiguous, got " + q.to_string());
  require_f32_rank3("out", out);
  if (!out.is_contiguous()) fail("out must be contiguous, got " + out.to_string());
  // The cache views may be strided (a slice of the full cache).
  require_f32_rank3("k_cache", k_cache);
  require_f32_rank3("v_cache", v_cache);
  if (q.shape() != out.shape()) {
    fail("q is " + q.shape().to_string() + " but out is " + out.shape().to_string());
  }
  if (k_cache.shape() != v_cache.shape()) {
    fail("k_cache is " + k_cache.shape().to_string() + " but v_cache is " +
         v_cache.shape().to_string());
  }

  const std::int64_t n_tokens = q.shape()[0];
  const std::int64_t n_q_heads = q.shape()[1];
  const std::int64_t head_dim = q.shape()[2];
  const std::int64_t n_kv = k_cache.shape()[0];
  const std::int64_t n_kv_heads = k_cache.shape()[1];

  if (k_cache.shape()[2] != head_dim) {
    fail("k_cache head_dim is " + std::to_string(k_cache.shape()[2]) + ", expected " +
         std::to_string(head_dim) + " (q head_dim)");
  }
  if (start_pos < 0) fail("start_pos must be >= 0, got " + std::to_string(start_pos));
  if (n_kv_heads <= 0 || n_q_heads % n_kv_heads != 0) {
    fail("n_q_heads " + std::to_string(n_q_heads) + " is not a multiple of n_kv_heads " +
         std::to_string(n_kv_heads));
  }
  // Written as a subtraction so a huge start_pos cannot overflow.
  if (start_pos > n_kv - n_tokens) {
    fail("cache holds " + std::to_string(n_kv) + " positions but the pass needs " +
         std::to_string(start_pos) + " + " + std::to_string(n_tokens));
  }
}

/// True if each [head_dim] row of a cache view is packed. Every view the
/// Tensor API can cut from a contiguous buffer qualifies, whatever its outer
/// strides; the kernel indexes rows through stride(0) and stride(1).
bool rows_are_packed(const Tensor& t) { return t.shape()[2] <= 1 || t.stride(2) == 1; }

}  // namespace

void attention(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
               std::int64_t start_pos, float scale, Tensor& out) {
  validate(q, k_cache, v_cache, start_pos, out);
  if (!rows_are_packed(k_cache) || !rows_are_packed(v_cache)) {
    // Not reachable through the Tensor API today; read it correctly, slowly,
    // rather than wrongly.
    ref::attention(q, k_cache, v_cache, start_pos, scale, out);
    return;
  }

  const std::int64_t n_tokens = q.shape()[0];
  const std::int64_t n_q_heads = q.shape()[1];
  const std::int64_t head_dim = q.shape()[2];
  const std::int64_t n_kv_heads = k_cache.shape()[1];
  const std::int64_t ks = k_cache.stride(0);
  const std::int64_t vs = v_cache.stride(0);
  const float* pk = k_cache.f32();
  const float* pv = v_cache.f32();
  const std::int64_t k_head = k_cache.stride(1);
  const std::int64_t v_head = v_cache.stride(1);

  attention_detail::run(q.f32(), out.f32(), n_tokens, n_q_heads, n_kv_heads, head_dim, start_pos,
                        scale, [&](std::int64_t g) {
                          return attention_detail::ContiguousKeys{pk + g * k_head, ks,
                                                                  pv + g * v_head, vs};
                        });
}

}  // namespace minillm::ops
