// minillm — model.h
//
// The Llama forward pass. One sequence, no batching, fp32 compute.
//
// THIS HEADER IS FROZEN. See docs/ARCHITECTURE.md. The tensor-parallel
// constructor and from_dir overload below were added with parallel.h, and
// set_overlap_chunks after them; they leave every single-process declaration
// as it was.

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

/// The groups a parallel Model runs on (docs/pipeline.md). `tensor` splits
/// every layer of a stage across its ranks (parallel.h); `pipeline` holds one
/// rank per stage, ordered by stage, and its rank r runs the layers
/// plan_pipeline(cfg, pipeline->size())[r]. Either may be nullptr: both null
/// is the single-process model, only `tensor` the tensor-parallel one.
struct ParallelGroups {
  Communicator* tensor = nullptr;
  Communicator* pipeline = nullptr;
};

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

  /// One rank of a pipeline-parallel, or TP x PP, model. `weights` is this
  /// rank's: stage_weights(full, cfg, layers, stage, stages), then, with a
  /// tensor group, shard_weights for its TP shard, then any conversion.
  /// Throws as the other constructors do, and for a tensor the stage does
  /// not use (another stage's layer, say).
  ///
  /// Every rank of every group must then call forward() with the same
  /// arguments in the same order. Stage 0 embeds, every stage runs its
  /// layers and sends the hidden states to the next stage over `pipeline`,
  /// the last stage computes the logits and broadcasts them over
  /// `pipeline`, so every rank returns the same logits. The KV cache holds
  /// this stage's layers only, indexed from 0: kv_cache().n_layers() ==
  /// layers().size(), cache layer l being model layer layers().begin + l.
  /// The hidden-state hook fires on each stage for its own layers' inputs
  /// (with the model-wide index), and for num_hidden_layers on the last
  /// stage only.
  Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len, ParallelGroups groups);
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

  /// from_dir for one rank of a pipeline-parallel or TP x PP model: reads the
  /// whole F32 checkpoint, keeps this rank's stage (stage_weights) and TP
  /// shard (shard_weights), frees the rest, then converts.
  static Model from_dir(const std::filesystem::path& model_dir, std::int64_t max_seq_len,
                        DType weight_dtype, ParallelGroups groups);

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
  /// The pipeline group; nullptr unless the model is pipeline-parallel.
  Communicator* pipeline_communicator() const;
  /// The decoder layers this rank runs: all of them without a pipeline.
  const ShardRange& layers() const;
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

  /// Overlaps communication with compute in a tensor-parallel forward(). By
  /// default (k <= 1) each row-parallel projection (o_proj, down_proj) is one
  /// matmul followed by a blocking allreduce of its whole [n, hidden] output.
  /// With k >= 2 that matmul is cut into up to k chunks of its output, and
  /// each chunk's allreduce is started (Communicator::start_allreduce_sum) as
  /// soon as the chunk is computed, so it can proceed while the next chunk
  /// is computed; progress() is called after each chunk's matmul, and every
  /// chunk is waited for before the residual add. The chunks:
  ///   decode (n == 1)  output features, each chunk a block of rows of the
  ///                    weight and the matching columns of the output, cut
  ///                    in multiples of 8 features (the last takes any rest)
  ///   prefill (n > 1)  token rows of the input and the output
  /// as evenly as those units allow; a pass cuts min(k, units) chunks. The
  /// cuts depend only on n, hidden_size and k, never on the rank, so every
  /// rank must be given the same k: like forward(), it is part of the
  /// collective contract.
  ///
  /// Every output element is the same dot product, reduced over the same
  /// ranks, so the logits stay within tol::kMatmul of the non-overlapped
  /// model's. A decode step's chunks give the very bits of the whole product
  /// (each matmul kernel computes an output feature the same way whichever
  /// features share its call), a prefill's need not (a kernel picks its
  /// tiling by the row count); and a communicator may sum a chunk in another
  /// order than the whole message, as Open MPI's algorithms depend on the
  /// message size. k <= 1 restores exactly the default pass: the same calls
  /// and the same bits. A single-process model has nothing to reduce, so
  /// there k is stored and changes nothing.
  void set_overlap_chunks(int k);
  /// The k set_overlap_chunks was last given, or 1 if none or k <= 1 (off).
  int overlap_chunks() const;

  /// Pipelines a prefill (docs/pipeline.md): with m >= 2, a forward() of n
  /// tokens runs as min(m, n) micro-batches of consecutive rows, each through
  /// every stage in turn, so stage s works on micro-batch j while stage s + 1
  /// works on j - 1. The results are those of calling forward() on the
  /// micro-batches one after another, bit for bit, and so within tolerance
  /// (not bitwise) of one whole-prompt pass: the kernels tile by row count.
  /// The hook sees each micro-batch's rows separately (the final-norm call
  /// once, with every row). Collective like set_overlap_chunks: every rank
  /// must be given the same m. Without a pipeline group, m is stored and
  /// changes nothing.
  void set_pipeline_microbatches(int m);
  /// The m last given, or 1 (off).
  int pipeline_microbatches() const;

 private:
  /// Both public constructors: comm is nullptr for a single-process model.
  Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len, Communicator* comm,
        Communicator* pipeline);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace minillm

#endif  // MINILLM_MODEL_H
