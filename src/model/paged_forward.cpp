// Model's PagedKVCache overloads — owned by the paged-KV workflow.
//
// A paged pass is model.cpp's pass, Impl::run(), with a different
// KvBackend (model_impl.h). The steps, as model.h documents them:
//
//   every check, before anything is written
//   cache.append(seq, start_pos, tokens)   rewind to start_pos, copy a shared
//                                          or cached block, take new blocks
//   Impl::run() through PagedCache: each layer's k_proj / v_proj write the
//     arena's staging rows, RoPE rotates the keys there, and attend() copies
//     the rows into the sequence's slots, a block's run at a time, then
//     calls paged_attention over [0, start_pos + n)
//   cache.commit(seq)                      full blocks may enter the prefix cache
//
// If the pass throws, the sequence is truncated back to start_pos instead,
// and nothing is committed.
//
// What differs from a pass on the model's own cache is only where k_proj
// and v_proj write (a staging buffer rather than the cache) and where
// attention reads (a block table rather than one view). The matmuls compute
// the same rows either way, the copy is exact, and paged_attention computes
// bit for bit what ops::attention does on the same keys (attention_kernel.h).
// So a paged pass returns the logits, and shows the hook the hidden states,
// that the same pass on the model's own cache does, to the bit, as long as
// the cache holds the same keys and values for the earlier positions;
// tests/paged_kv checks that.
//
// The staging copy costs 2 * n * kv_dim floats per layer, against the
// projections' n * kv_dim * hidden multiply-adds each: noise.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "minillm/model.h"
#include "minillm/paged_kv_cache.h"
#include "model_impl.h"

namespace minillm {
namespace {

[[noreturn]] void bad_argument(const std::string& message) {
  throw std::invalid_argument("Model: " + message);
}

std::string str(std::int64_t v) { return std::to_string(v); }

/// One sequence of a PagedKVCache, for one pass over positions
/// [start_pos, start_pos + n) that append() has already made room for.
class PagedCache final : public model_detail::KvBackend {
 public:
  PagedCache(PagedKVCache& cache, SeqId seq, std::int64_t start_pos, std::int64_t n,
             std::int64_t kv_dim)
      : cache_(cache), seq_(seq), start_pos_(start_pos), n_(n), kv_dim_(kv_dim) {}

  /// The pass's keys and values cross block boundaries in general, so the
  /// projections write the arena's staging rows; attend() stores them.
  std::pair<Tensor, Tensor> new_rows(std::int64_t, const Tensor& stage_k,
                                     const Tensor& stage_v) override {
    k_rows_ = stage_k;
    v_rows_ = stage_v;
    return {stage_k, stage_v};
  }

  void attend(std::int64_t layer, const Tensor& q, float scale, Tensor& out) override {
    store(layer, k_rows_.f32(), &PagedKVCache::k_slot);
    store(layer, v_rows_.f32(), &PagedKVCache::v_slot);
    paged_attention(q, cache_, seq_, layer, start_pos_, scale, out);
  }

 private:
  using SlotFn = float* (PagedKVCache::*)(SeqId, std::int64_t, std::int64_t);

  /// Copies the n staged [kv_dim] rows into the sequence's slots, one
  /// memcpy per block the positions span: a block's slots are contiguous.
  void store(std::int64_t layer, const float* rows, SlotFn slot) {
    const std::int64_t bs = cache_.block_size();
    for (std::int64_t t = 0; t < n_;) {
      const std::int64_t pos = start_pos_ + t;
      const std::int64_t run = std::min(bs - pos % bs, n_ - t);
      std::memcpy((cache_.*slot)(seq_, layer, pos), rows + t * kv_dim_,
                  static_cast<std::size_t>(run * kv_dim_) * sizeof(float));
      t += run;
    }
  }

  PagedKVCache& cache_;
  SeqId seq_;
  std::int64_t start_pos_;
  std::int64_t n_;
  std::int64_t kv_dim_;
  Tensor k_rows_;
  Tensor v_rows_;
};

/// Every check the paged overloads document, then append, the pass and
/// commit. A template only so that it can take Model::Impl, which is private
/// to Model, as a deduced type: the two member functions below are its only
/// callers. `fn` names the caller in messages.
template <class Impl>
std::span<const float> run_paged(Impl& impl, PagedKVCache& cache, SeqId seq,
                                 std::span<const std::int32_t> tokens, std::int64_t start_pos,
                                 bool all_logits, const char* fn) {
  const ModelConfig& cfg = impl.config;
  const std::string name = fn;

  if (cache.n_layers() != cfg.num_hidden_layers ||
      cache.n_kv_heads() != cfg.num_key_value_heads || cache.head_dim() != cfg.head_dim) {
    bad_argument(name + ": the cache is " + str(cache.n_layers()) + " layers x " +
                 str(cache.n_kv_heads()) + " KV heads x head_dim " + str(cache.head_dim()) +
                 ", the model " + str(cfg.num_hidden_layers) + " x " +
                 str(cfg.num_key_value_heads) + " x " + str(cfg.head_dim));
  }
  impl.check_tokens(tokens, fn);
  const auto n = static_cast<std::int64_t>(tokens.size());
  if (all_logits && n > Model::kMaxForwardAllTokens) {
    bad_argument(name + ": " + str(n) + " tokens, but one call takes at most " +
                 str(Model::kMaxForwardAllTokens) +
                 " (Model::kMaxForwardAllTokens, the rows its logits scratch holds)");
  }
  if (n > impl.cache.max_seq_len()) {
    bad_argument(name + ": " + str(n) + " tokens, but one pass takes at most " +
                 str(impl.cache.max_seq_len()) +
                 " (the max_seq_len the model's scratch is sized for)");
  }
  if (!cache.contains(seq)) {
    throw std::out_of_range("Model: " + name + ": sequence " + str(seq) +
                            " is not a live sequence of the cache");
  }
  const std::int64_t len = cache.length(seq);
  if (start_pos < 0 || start_pos > len) {
    bad_argument(name + ": start_pos " + str(start_pos) + " is outside [0, " + str(len) +
                 "], the positions sequence " + str(seq) + " holds");
  }
  if (n > cfg.max_position_embeddings - start_pos) {
    bad_argument(name + ": start_pos " + str(start_pos) + " + " + str(n) + " tokens exceeds the " +
                 str(cfg.max_position_embeddings) + " positions the model has embeddings for");
  }
  // A caller may pass a span of the sequence's own tokens, to recompute
  // positions from them; append() may reallocate those, so the pass reads a
  // copy.
  std::vector<std::int32_t> own_copy;
  const std::span<const std::int32_t> held = cache.tokens(seq);
  const std::less<const std::int32_t*> before;
  if (!held.empty() && !before(tokens.data(), held.data()) &&
      before(tokens.data(), held.data() + held.size())) {
    own_copy.assign(tokens.begin(), tokens.end());
    tokens = own_copy;
  }
  // All or nothing: if the pool cannot supply the blocks, nothing changed.
  try {
    cache.append(seq, start_pos, tokens);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error("Model: " + name + ": " + e.what());
  }

  // A pass that throws (the hidden-state hook may) has written some layers'
  // keys and values and not others. The sequence must not keep those
  // positions, or the next commit() would cache a half-written block for
  // other sequences to reuse (invariant 4), so it goes back to start_pos,
  // where append() left the positions before it.
  PagedCache kv(cache, seq, start_pos, n, cfg.kv_dim());
  std::span<const float> logits;
  try {
    logits = impl.run(tokens, start_pos, kv, all_logits ? n : 1);
  } catch (...) {
    cache.truncate(seq, start_pos);
    throw;
  }
  cache.commit(seq);
  return logits;
}

}  // namespace

std::span<const float> Model::forward(PagedKVCache& cache, SeqId seq,
                                      std::span<const std::int32_t> tokens,
                                      std::int64_t start_pos) {
  return run_paged(*impl_, cache, seq, tokens, start_pos, false, "forward");
}

std::span<const float> Model::forward_all(PagedKVCache& cache, SeqId seq,
                                          std::span<const std::int32_t> tokens,
                                          std::int64_t start_pos) {
  return run_paged(*impl_, cache, seq, tokens, start_pos, true, "forward_all");
}

}  // namespace minillm
