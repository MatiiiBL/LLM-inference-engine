// minillm — model.h
//
// The Llama forward pass. One sequence per call, no batching, fp32 compute.
//
// A pass runs against the model's own KVCache (forward, forward_all) or
// against one sequence of a PagedKVCache (the overloads taking one). Both
// run the same layers; only where keys and values live differs.
//
// THIS HEADER IS FROZEN. See docs/ARCHITECTURE.md.

#ifndef MINILLM_MODEL_H
#define MINILLM_MODEL_H

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>

#include "minillm/config.h"
#include "minillm/kv_cache.h"
#include "minillm/loader.h"
#include "minillm/paged_kv_cache.h"
#include "minillm/tensor.h"

namespace minillm {

/// Replaces, in place, the tensors quantize_weights_q8_0 replaces (below)
/// with convert_to_bf16 copies; norm weights stay F32. Lossless by contract:
/// if any of those tensors holds a value bf16 cannot represent (bf16_exact is
/// false, as for an F32-stored checkpoint), it throws std::invalid_argument
/// naming the first such tensor before replacing anything, so a BF16 model
/// computes exactly the matrices the F32 one does. Each F32 tensor is freed
/// as soon as its BF16 copy replaces it. Throws std::runtime_error if a
/// required tensor is missing.
void convert_weights_bf16(Weights& weights, const ModelConfig& cfg);

/// Replaces, in place, the seven projections of every layer (q, k, v, o,
/// gate, up, down) and model.embed_tokens.weight with quantize_q8_0 copies;
/// lm_head.weight too when it is present (untied). With tied embeddings the
/// one Q8_0 table serves as both the lookup and lm_head. Norm weights stay
/// F32. Each F32 tensor is freed as soon as its Q8_0 copy replaces it, so
/// peak memory stays at the F32 size. Throws like quantize_q8_0, or
/// std::runtime_error if a required tensor is missing.
void quantize_weights_q8_0(Weights& weights, const ModelConfig& cfg);

/// A loaded model plus its KV cache.
///
/// One forward pass (see docs/ARCHITECTURE.md for the full data flow):
///   h = embed_tokens[tokens]
///   for each layer: h += attn(rmsnorm(h)); h += mlp(rmsnorm(h))
///   h = rmsnorm(h); logits = h · lm_headᵀ   (last token, or every token)
class Model {
 public:
  /// The most tokens one forward_all() call takes. Its logits scratch holds
  /// this many rows of vocab_size floats (6.3 MB for SmolLM2's 49152), not
  /// one row per position the model can cache. A speculative decoder
  /// verifies k draft tokens with k + 1 rows, so k <= 31.
  static constexpr std::int64_t kMaxForwardAllTokens = 32;

  /// Takes ownership of the weights. `max_seq_len` sizes the KV cache and is
  /// capped by cfg.max_position_embeddings.
  ///
  /// `kv_dtype` is what the model's own KV cache stores keys and values as.
  /// F32, the default, is exact. BF16 is opt-in and lossy: it halves the
  /// cache, and every key (after RoPE) and value is rounded to bf16 when the
  /// pass that computed it stores it, so that position's own attention reads
  /// it rounded too. The logits differ from an F32 cache's by the rounding
  /// (tests/model holds KL and top-1 agreement on SmolLM2 to a budget). They
  /// also agree less closely across paths than with an F32 cache: prefill,
  /// decode and forward_all() compute keys and values that differ in their
  /// last bits, and rounding can turn that into one bf16 step, so logits for
  /// the same position can differ by ~1e-2 (the distributions hardly at all).
  /// Any other dtype throws std::invalid_argument.
  ///
  /// Throws std::runtime_error if a required tensor is missing or has the
  /// wrong shape for `cfg` — all shape checking happens here, so the forward
  /// pass itself can assume consistency.
  ///
  /// The projections and the embedding (and an untied lm_head) may each be
  /// F32, BF16 or Q8_0, as convert_weights_bf16 and quantize_weights_q8_0
  /// leave them; every other tensor must be F32. A tensor of any other dtype
  /// is a std::runtime_error.
  Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len,
        DType kv_dtype = DType::F32);
  ~Model();

  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// Loads config.json + the safetensors checkpoint from a model directory.
  /// `weight_dtype` F32 (the default) keeps the weights as loaded; BF16 runs
  /// convert_weights_bf16 on them first (and so throws for a checkpoint that
  /// bf16 cannot hold exactly), Q8_0 quantize_weights_q8_0. `kv_dtype` is
  /// the constructor's. Any other dtype for either throws
  /// std::invalid_argument before anything is read.
  static Model from_dir(const std::filesystem::path& model_dir, std::int64_t max_seq_len,
                        DType weight_dtype = DType::F32, DType kv_dtype = DType::F32);

  /// Runs `tokens` through the model, appending their keys and values to the
  /// KV cache at positions [start_pos, start_pos + tokens.size()).
  ///
  /// Returns the logits for the LAST token only: a [vocab_size] span into
  /// model-owned scratch, valid until the next forward() call. Prefill and
  /// decode are the same call — prefill passes the whole prompt with
  /// start_pos = 0, decode passes one token with start_pos = cache length.
  ///
  /// start_pos may be anywhere in [0, kv_cache().seq_len()]. Below it, the
  /// pass rewinds: positions from start_pos on are overwritten, and
  /// seq_len() becomes start_pos + tokens.size(). That is all a speculative
  /// decoder's rollback of rejected draft tokens takes; with no pass to run,
  /// kv_cache().set_seq_len(len) rewinds alone.
  ///
  /// Throws std::invalid_argument if tokens is empty, if an id is outside
  /// [0, vocab_size), if start_pos is negative or past kv_cache().seq_len(),
  /// or if start_pos + tokens.size() exceeds the cache — every check before
  /// anything is written, so a rejected call leaves the cache and the
  /// previous call's logits as they were. If the pass itself throws (from
  /// the hidden-state hook, say), seq_len() becomes start_pos: no position
  /// the pass may have partly overwritten stays in the cache.
  std::span<const float> forward(std::span<const std::int32_t> tokens, std::int64_t start_pos);

  /// forward(), returning the logits for EVERY token of the pass: a
  /// [tokens.size() * vocab_size] span, row-major, whose row t (at offset
  /// t * vocab_size) predicts the token after tokens[t], at position
  /// start_pos + t + 1. Valid until the next pass of any kind. The layers run
  /// exactly as in forward(); the last row is what forward() returns for the
  /// same call, up to the reassociation ops::matmul may do when the LM head
  /// runs on several rows at once (tol::kMatmul).
  ///
  /// This is the verification pass of speculative decoding: the last
  /// accepted token plus k draft tokens in, k + 1 next-token distributions
  /// out, for one pass over the weights.
  ///
  /// Throws like forward(), and std::invalid_argument if tokens.size() >
  /// kMaxForwardAllTokens.
  std::span<const float> forward_all(std::span<const std::int32_t> tokens,
                                     std::int64_t start_pos);

  /// forward() against sequence `seq` of `cache` instead of the model's own
  /// KVCache, which the paged overloads neither read nor write. The pass:
  ///
  ///   cache.append(seq, start_pos, tokens)   rewinds to start_pos, makes room
  ///   every layer: keys and values of the new positions through the block
  ///                table, then paged_attention over [0, start_pos + n)
  ///   cache.commit(seq)
  ///
  /// so a block another sequence shares is copied before it is written,
  /// never changed under it. The logits, and every hidden state the hook
  /// sees, are those forward() computes on the model's own cache for the
  /// same tokens at the same positions, up to the reassociation
  /// paged_attention may do (tol::kAttention per layer), when that cache is
  /// F32: a PagedKVCache stores F32 whatever the model's own kv_dtype.
  ///
  /// One model serves any number of paged sequences, one pass at a time. A
  /// paged sequence may grow to cfg.max_position_embeddings positions: only
  /// one pass's tokens, which the model's scratch holds, are bounded by
  /// max_seq_len.
  ///
  /// Throws std::invalid_argument if the cache's geometry (layers, KV heads,
  /// head_dim) is not the model's, if tokens is empty or holds an id outside
  /// [0, vocab_size), if tokens.size() exceeds kv_cache().max_seq_len(), if
  /// start_pos is outside [0, cache.length(seq)], or if start_pos +
  /// tokens.size() exceeds cfg.max_position_embeddings; std::out_of_range if
  /// seq is not a live sequence of the cache; std::runtime_error if the
  /// cache cannot supply the blocks. Every check happens before anything is
  /// written. If the pass itself throws (from the hidden-state hook, say),
  /// the sequence is truncated to start_pos and nothing is committed, so it
  /// never keeps a position whose keys and values the pass did not finish.
  std::span<const float> forward(PagedKVCache& cache, SeqId seq,
                                 std::span<const std::int32_t> tokens, std::int64_t start_pos);

  /// forward_all() against sequence `seq` of `cache`: the paged forward()
  /// above, returning every token's logits as forward_all() does. Throws
  /// like both.
  std::span<const float> forward_all(PagedKVCache& cache, SeqId seq,
                                     std::span<const std::int32_t> tokens,
                                     std::int64_t start_pos);

  const ModelConfig& config() const;
  KVCache& kv_cache();
  const KVCache& kv_cache() const;

  /// Clears the model's own KV cache so the next forward() can start at
  /// position 0. A PagedKVCache is not the model's; erase its sequences.
  void reset();

  /// Observer for hidden states, used to compare against the oracle.
  /// Signature: (index, hidden) where `hidden` is a [n_tokens, hidden_size]
  /// view valid only for the duration of the call.
  ///
  /// Indices match transformers' `output_hidden_states` tuple exactly:
  ///   0 .. num_hidden_layers-1 : the INPUT to decoder layer i
  ///                              (index 0 is the embedding output)
  ///   num_hidden_layers        : hidden states AFTER the final norm
  /// so there are num_hidden_layers + 1 calls per forward pass.
  using HiddenStateHook = std::function<void(std::int64_t index, const Tensor& hidden)>;
  /// Installs (or, with a default-constructed hook, removes) the observer.
  void set_hidden_state_hook(HiddenStateHook hook);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace minillm

#endif  // MINILLM_MODEL_H
