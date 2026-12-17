// minillm — model.h
//
// The Llama forward pass. One sequence, no batching, fp32 compute.
//
// THIS HEADER IS FROZEN. See docs/ARCHITECTURE.md. The tensor-parallel
// constructor and from_dir overload below were added with parallel.h, and
// leave every single-process declaration as it was.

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
#include "minillm/parallel.h"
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
///   h = rmsnorm(h); logits = h · lm_headᵀ   (last token only)
class Model {
 public:
  /// Takes ownership of the weights. `max_seq_len` sizes the KV cache and is
  /// capped by cfg.max_position_embeddings.
  ///
  /// Throws std::runtime_error if a required tensor is missing or has the
  /// wrong shape for `cfg` — all shape checking happens here, so the forward
  /// pass itself can assume consistency.
  ///
  /// The projections and the embedding (and an untied lm_head) may each be
  /// F32, BF16 or Q8_0, as convert_weights_bf16 and quantize_weights_q8_0
  /// leave them; every other tensor must be F32. A tensor of any other dtype
  /// is a std::runtime_error.
  Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len);

  /// One rank of a tensor-parallel model (parallel.h). `cfg` is the WHOLE
  /// model's config and `shard` this rank's weights, shard_weights(full, cfg,
  /// plan_tensor_parallel(cfg, comm.size())[comm.rank()]), possibly converted
  /// to BF16 or Q8_0 as for the single-process constructor. The constructor
  /// checks every tensor against that shard's shapes and throws as the
  /// single-process one does; with tied embeddings the LM head is a view of
  /// the shard's vocabulary rows of the (replicated) embedding.
  ///
  /// `comm` must outlive the Model. forward() is then collective: every rank
  /// must call it with the same arguments in the same order, and the
  /// returned logits (all vocab_size of them) are bit-identical on every
  /// rank. reset() and the hook stay local. The KV cache holds this rank's
  /// KV heads only: kv_cache().n_kv_heads() == shard().kv_heads.size().
  Model(ModelConfig cfg, Weights shard, std::int64_t max_seq_len, Communicator& comm);
  ~Model();

  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// Loads config.json + the safetensors checkpoint from a model directory.
  /// `weight_dtype` F32 (the default) keeps the weights as loaded; BF16 runs
  /// convert_weights_bf16 on them first (and so throws for a checkpoint that
  /// bf16 cannot hold exactly), Q8_0 quantize_weights_q8_0. Any other dtype
  /// throws std::invalid_argument before anything is read.
  static Model from_dir(const std::filesystem::path& model_dir, std::int64_t max_seq_len,
                        DType weight_dtype = DType::F32);

  /// from_dir for one rank of a tensor-parallel model: every rank reads the
  /// whole F32 checkpoint, keeps its shard (shard_weights), frees the rest,
  /// then converts the shard to `weight_dtype`. Collective only in that every
  /// rank must call it, since the Model it returns is.
  static Model from_dir(const std::filesystem::path& model_dir, std::int64_t max_seq_len,
                        DType weight_dtype, Communicator& comm);

  /// Runs `tokens` through the model, appending their keys and values to the
  /// KV cache at positions [start_pos, start_pos + tokens.size()).
  ///
  /// Returns the logits for the LAST token only: a [vocab_size] span into
  /// model-owned scratch, valid until the next forward() call. Prefill and
  /// decode are the same call — prefill passes the whole prompt with
  /// start_pos = 0, decode passes one token with start_pos = cache length.
  ///
  /// Throws std::invalid_argument if tokens is empty, if an id is outside
  /// [0, vocab_size), or if start_pos + tokens.size() exceeds the cache.
  std::span<const float> forward(std::span<const std::int32_t> tokens, std::int64_t start_pos);

  /// The whole model's config, tensor-parallel or not.
  const ModelConfig& config() const;
  /// What this rank holds: for a single-process model, every head, feature
  /// and vocabulary row.
  const RankShard& shard() const;
  /// The group a tensor-parallel model runs on; nullptr for a single-process
  /// model.
  Communicator* communicator() const;
  KVCache& kv_cache();
  const KVCache& kv_cache() const;

  /// Clears the KV cache so the next forward() can start at position 0.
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
  /// Both public constructors: comm is nullptr for a single-process model.
  Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len, Communicator* comm);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace minillm

#endif  // MINILLM_MODEL_H
