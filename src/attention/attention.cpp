// ops::attention — owned by workflow 06.
//
// Causal grouped-query attention in one pass over the keys, with an online
// softmax. The kernel itself — key blocks, GQA tiles, registers, f32x4
// arithmetic, the thread split — is in attention_kernel.h, which
// paged_attention.cpp shares: this file validates a call and hands the
// kernel the K/V views, one strided run of keys per KV head.
//
// The K/V views are F32, or BF16 (a BF16 KVCache's). The kernel is the same
// for both, instantiated on the element type: a bf16 is widened exactly as
// it is loaded, and the arithmetic after the load does not change, so a
// BF16 cache gives bit for bit the F32 result on its widened values.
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
/// whichever implementation it reaches; and the cache views' dtype, which
/// the reference requires to be F32 and ops:: also takes as BF16.
void validate(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
              std::int64_t start_pos, const Tensor& out) {
  require_f32_rank3("q", q);
  if (!q.is_contiguous()) fail("q must be contiguous, got " + q.to_string());
  require_f32_rank3("out", out);
  if (!out.is_contiguous()) fail("out must be contiguous, got " + out.to_string());
  // The cache views may be strided (a slice of the full cache).
  if (k_cache.dtype() != DType::F32 && k_cache.dtype() != DType::BF16) {
    fail("k_cache must be f32 or bf16, got " + k_cache.to_string());
  }
  if (v_cache.dtype() != k_cache.dtype()) {
    fail("v_cache must be " + std::string(dtype_name(k_cache.dtype())) + " like k_cache, got " +
         v_cache.to_string());
  }
  if (k_cache.ndim() != 3) fail("k_cache must have rank 3, got " + k_cache.to_string());
  if (v_cache.ndim() != 3) fail("v_cache must have rank 3, got " + v_cache.to_string());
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

/// The kernel over K/V views whose elements are T: float for F32, the bf16
/// bits (std::uint16_t) for BF16. The views have been validated and their
/// rows are packed.
template <class T>
void run_kernel(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
                std::int64_t start_pos, float scale, Tensor& out) {
  const std::int64_t n_tokens = q.shape()[0];
  const std::int64_t n_q_heads = q.shape()[1];
  const std::int64_t head_dim = q.shape()[2];
  const std::int64_t n_kv_heads = k_cache.shape()[1];
  const std::int64_t ks = k_cache.stride(0);
  const std::int64_t vs = v_cache.stride(0);
  const T* pk = k_cache.data_as<T>();
  const T* pv = v_cache.data_as<T>();
  const std::int64_t k_head = k_cache.stride(1);
  const std::int64_t v_head = v_cache.stride(1);

  attention_detail::run(q.f32(), out.f32(), n_tokens, n_q_heads, n_kv_heads, head_dim, start_pos,
                        scale, [&](std::int64_t g) {
                          return attention_detail::ContiguousKeys<T>{pk + g * k_head, ks,
                                                                     pv + g * v_head, vs};
                        });
}

}  // namespace

void attention(const Tensor& q, const Tensor& k_cache, const Tensor& v_cache,
               std::int64_t start_pos, float scale, Tensor& out) {
  validate(q, k_cache, v_cache, start_pos, out);
  const bool bf16 = k_cache.dtype() == DType::BF16;
  if (!rows_are_packed(k_cache) || !rows_are_packed(v_cache)) {
    // Not reachable through the Tensor API today; read it correctly, slowly,
    // rather than wrongly. ref:: takes F32 only, and a packed copy of a BF16
    // view is what the kernel reads anyway.
    if (bf16) {
      attention(q, k_cache.copy_contiguous(), v_cache.copy_contiguous(), start_pos, scale, out);
    } else {
      ref::attention(q, k_cache, v_cache, start_pos, scale, out);
    }
    return;
  }

  if (bf16) {
    run_kernel<std::uint16_t>(q, k_cache, v_cache, start_pos, scale, out);
  } else {
    run_kernel<float>(q, k_cache, v_cache, start_pos, scale, out);
  }
}

}  // namespace minillm::ops
