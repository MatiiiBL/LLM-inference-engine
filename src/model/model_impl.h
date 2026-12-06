// Model internals shared by the files that run passes. Private to src/model/.
//
// model.cpp runs passes against the model's own KVCache (forward,
// forward_all); paged_forward.cpp runs them against one sequence of a
// PagedKVCache. Both call the one pass, Model::Impl::run(), which reaches
// keys and values only through a KvBackend. So the layer loop exists once,
// and a paged pass computes exactly what a contiguous one does except for
// where its new keys and values are stored and where attention reads them.

#ifndef MINILLM_SRC_MODEL_MODEL_IMPL_H
#define MINILLM_SRC_MODEL_MODEL_IMPL_H

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "minillm/config.h"
#include "minillm/kv_cache.h"
#include "minillm/model.h"
#include "minillm/runtime.h"
#include "minillm/tensor.h"
#include "scratch.h"

namespace minillm {
namespace model_detail {

/// One decoder layer's weights, by handle.
struct LayerWeights {
  Tensor input_norm;  ///< [hidden]
  Tensor q_proj;      ///< [n_heads * head_dim, hidden]
  Tensor k_proj;      ///< [n_kv_heads * head_dim, hidden]
  Tensor v_proj;      ///< [n_kv_heads * head_dim, hidden]
  Tensor o_proj;      ///< [hidden, n_heads * head_dim]
  Tensor post_norm;   ///< [hidden]
  Tensor gate_proj;   ///< [intermediate, hidden]
  Tensor up_proj;     ///< [intermediate, hidden]
  Tensor down_proj;   ///< [hidden, intermediate]
};

/// Where one pass's keys and values live. A backend is made for one pass,
/// which covers positions [start_pos, start_pos + n) of one sequence; the
/// caller has checked the pass against the cache and made room for it.
/// Model::Impl::run() calls, for each layer in ascending order, new_rows()
/// once and then attend() once.
class KvBackend {
 public:
  virtual ~KvBackend() = default;

  /// The two [n, kv_dim] F32 contiguous tensors that `layer`'s k_proj and
  /// v_proj write the pass's new keys and values into; RoPE then rotates the
  /// keys in place. A backend that holds those positions of a layer as one
  /// contiguous run returns views of it. Any other returns `stage_k` and
  /// `stage_v` (arena scratch of that shape) and copies them into the cache
  /// in attend().
  virtual std::pair<Tensor, Tensor> new_rows(std::int64_t layer, const Tensor& stage_k,
                                             const Tensor& stage_v) = 0;

  /// out = attention of q ([n, n_heads, head_dim], RoPE'd) over positions
  /// [0, start_pos + n) of `layer`, the pass's own included, as
  /// ops::attention defines it.
  virtual void attend(std::int64_t layer, const Tensor& q, float scale, Tensor& out) = 0;
};

}  // namespace model_detail

struct Model::Impl {
  Impl(ModelConfig cfg, std::int64_t max_seq_len, DType kv_dtype)
      : config(std::move(cfg)),
        cache(KVCache::for_model(config, max_seq_len, kv_dtype)),
        arena(model_detail::scratch_bytes(
            config, max_seq_len, std::min(Model::kMaxForwardAllTokens, max_seq_len))),
        attention_scale(config.attention_scale()) {}

  ModelConfig config;
  Tensor embed_tokens;  ///< [vocab, hidden]
  std::vector<model_detail::LayerWeights> layers;
  Tensor final_norm;  ///< [hidden]
  Tensor lm_head;     ///< [vocab, hidden]; the embed_tokens handle itself when tied
  KVCache cache;
  Arena arena;
  float attention_scale;
  Model::HiddenStateHook hook;

  /// Throws std::invalid_argument ("Model: <fn>: ...") if tokens is empty or
  /// holds an id outside [0, vocab_size).
  void check_tokens(std::span<const std::int32_t> tokens, const char* fn) const;

  /// The forward pass of docs/ARCHITECTURE.md §4 for tokens at positions
  /// [start_pos, start_pos + n), with keys and values through `kv`. Returns
  /// the logits of the pass's last `logit_rows` tokens (1 <= logit_rows <= n,
  /// and <= the rows the arena was sized for): a [logit_rows * vocab_size]
  /// span into the arena, row-major, valid until the next run(). Checks
  /// nothing: every caller has checked its arguments, so that a rejected call
  /// leaves the arena — and the previous call's logits — untouched.
  std::span<const float> run(std::span<const std::int32_t> tokens, std::int64_t start_pos,
                             model_detail::KvBackend& kv, std::int64_t logit_rows);

  /// A pass against the model's own KVCache (model.cpp): every check
  /// forward() documents, then run() with one row of logits, or one per
  /// token when `all_logits` (forward_all). `fn` names the caller in
  /// messages.
  std::span<const float> run_on_own_cache(std::span<const std::int32_t> tokens,
                                          std::int64_t start_pos, bool all_logits,
                                          const char* fn);
};

}  // namespace minillm

#endif  // MINILLM_SRC_MODEL_MODEL_IMPL_H
