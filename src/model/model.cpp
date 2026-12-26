// Model — the forward pass, assembled from the loader, the ops and the KV cache.
//
// The data flow is docs/ARCHITECTURE.md §4, step for step. The constructor
// does every check that depends on the checkpoint, so forward() checks only
// its own arguments and then runs straight through.
//
// Memory: the weights are held by handle (Tensor copies share storage, so
// nothing is copied, including the tied LM head). The projections and the
// embedding may be BF16 or Q8_0 (convert_weights_bf16, quantize_weights_q8_0);
// forward() never looks at a dtype, because ops::matmul and ops::embedding
// dispatch on it. The KV cache and one Arena are allocated in the
// constructor, both sized for max_seq_len; forward() rewinds the arena and
// carves its buffers from it (src/model/scratch.h), so a pass never touches
// the heap.
//
// Keys and values are projected straight into the cache: positions
// [start_pos, start_pos + n) of one layer are a contiguous [n, kv_dim] block,
// so the k_proj/v_proj matmuls write there and RoPE rotates the keys in place.
// The cache therefore always holds post-RoPE keys, and store() is never
// needed.
//
// Single-threaded on purpose: any parallelism lives inside the ops.
//
// Tensor parallelism (parallel.h) is the same pass on narrower tensors: a
// rank's q/attn/gate/up buffers, KV cache and LM head cover its shard only,
// and three collectives stitch the shards together: an allreduce after
// o_proj and after down_proj (each rank's output is a partial sum over its
// heads or features), and an allgather of the logits. A single-process
// model is a one-rank shard with no communicator and makes none of those
// calls.
//
// With set_overlap_chunks(k >= 2), the two allreduces of a layer are no
// longer blocking calls after their matmul: the matmul is cut into chunks of
// its output (row_parallel_overlapped below) and each chunk's allreduce is
// started as soon as the chunk exists, so the reduction of one chunk can run
// while the next is computed. Off (the default), the pass makes exactly the
// calls it always made.

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "minillm/model.h"
#include "minillm/ops.h"
#include "minillm/runtime.h"
#include "scratch.h"

namespace minillm {
namespace {

[[noreturn]] void fail(const std::string& message) {
  throw std::runtime_error("Model: " + message);
}

[[noreturn]] void bad_argument(const std::string& message) {
  throw std::invalid_argument("Model: " + message);
}

/// validate(), plus the one thing ops::rope would otherwise only reject on
/// the first forward(): RoPE rotates pairs, so head_dim must be even.
void check_config(const ModelConfig& cfg) {
  cfg.validate();
  if (cfg.head_dim % 2 != 0) {
    fail("head_dim must be even for RoPE, got " + std::to_string(cfg.head_dim));
  }
}

/// max_seq_len capped at the model's context, as model.h promises.
std::int64_t checked_max_seq_len(const ModelConfig& cfg, std::int64_t max_seq_len) {
  if (max_seq_len <= 0) {
    bad_argument("max_seq_len must be positive, got " + std::to_string(max_seq_len));
  }
  return max_seq_len < cfg.max_position_embeddings ? max_seq_len : cfg.max_position_embeddings;
}

/// What a tensor may be stored as: norms are always F32, while the
/// projections, the embedding and an untied LM head may also be BF16 or Q8_0.
enum class Stored { kF32, kWeight };

/// Looks tensors up by name and checks each against the shape `cfg` implies,
/// remembering which names it has handed out so that leftovers can be
/// reported afterwards.
class TensorBinder {
 public:
  explicit TensorBinder(const Weights& weights) : weights_(weights) {}

  /// The tensor `name`, which must exist with exactly `shape`, stored as
  /// `stored` allows.
  const Tensor& require(const std::string& name, const Shape& shape,
                        Stored stored = Stored::kF32) {
    const Tensor* t = weights_.find(name);
    if (t == nullptr) {
      fail("missing tensor '" + name + "': expected f32" + shape.to_string() +
           ", the checkpoint has none");
    }
    check(name, *t, shape, stored);
    used_.insert(name);
    return *t;
  }

  /// Throws naming the first tensor that no require() call asked for.
  void reject_unused() const {
    if (weights_.size() == used_.size()) return;
    for (const std::string& name : weights_.names()) {
      if (used_.count(name) == 0) {
        fail("unexpected tensor '" + name + "' (" + weights_.get(name).to_string() + "): " +
             std::to_string(weights_.size() - used_.size()) +
             " tensor(s) in the checkpoint are not part of the model this config describes");
      }
    }
  }

  void mark_used(const std::string& name) { used_.insert(name); }

  /// A misshapen tensor of an allowed dtype is reported against the same
  /// dtype; a disallowed dtype against every dtype the slot takes.
  static void check(const std::string& name, const Tensor& t, const Shape& shape, Stored stored) {
    const bool dtype_ok =
        t.dtype() == DType::F32 ||
        (stored == Stored::kWeight && (t.dtype() == DType::BF16 || t.dtype() == DType::Q8_0));
    if (!dtype_ok || t.shape() != shape) {
      const char* expected = dtype_ok                    ? dtype_name(t.dtype())
                             : stored == Stored::kWeight ? "f32, bf16 or q8_0"
                                                         : "f32";
      fail("tensor '" + name + "' is " + dtype_name(t.dtype()) + t.shape().to_string() +
           ", expected " + expected + shape.to_string());
    }
    if (!t.is_contiguous()) fail("tensor '" + name + "' is not contiguous: " + t.to_string());
  }

 private:
  const Weights& weights_;
  std::set<std::string> used_;
};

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

/// Every head, feature and vocabulary row: a single-process model's shard.
RankShard whole_model(const ModelConfig& cfg) {
  return {{0, cfg.num_attention_heads}, {0, cfg.num_key_value_heads},
          {0, cfg.intermediate_size}, {0, cfg.vocab_size}};
}

model_detail::ScratchDims scratch_dims(const ModelConfig& cfg, const RankShard& shard) {
  model_detail::ScratchDims d = model_detail::ScratchDims::of(cfg);
  d.q_heads = shard.q_heads.size();
  d.ffn = shard.ffn.size();
  d.vocab_shard = shard.vocab.size();
  return d;
}

/// Decode chunks are cut in multiples of this many output features: whole
/// 32-byte groups of the output, and whole multi-row tiles of the matmul
/// kernels, wherever the cut falls.
constexpr std::int64_t kOverlapFeatureGranule = 8;

/// Where chunk j of `total` items cut into `chunks` pieces begins, in whole
/// `granule`s except that the last piece takes the remainder; j == chunks
/// gives `total`. No piece is empty when chunks <= max(1, total / granule).
std::int64_t chunk_begin(std::int64_t total, std::int64_t granule, std::int64_t chunks,
                         std::int64_t j) {
  if (j >= chunks) return total;
  return j * (total / granule) / chunks * granule;
}

/// out = x · wᵀ, then the allreduce of out, overlapped: the product is
/// computed in up to `chunks` pieces, and each piece's allreduce is started
/// as soon as it is computed. For one token the pieces are blocks of output
/// features (rows of w, a contiguous run of out's one row); for several,
/// blocks of token rows (of x and out). Either way each op sees contiguous
/// tensors, and every element of out is the same dot product the single
/// matmul would compute. Returns once every piece is reduced.
///
/// `requests` is scratch with room for every piece, so this never allocates.
void row_parallel_overlapped(const Tensor& x, const Tensor& w, Tensor& out, std::int64_t chunks,
                             Communicator& comm, std::vector<Communicator::Request>& requests) {
  const std::int64_t n = x.dim(0);
  requests.clear();
  if (n == 1) {
    const std::int64_t width = out.dim(1);
    // One chunk per granule at most: the same cuts a larger k would make,
    // without visiting its empty pieces.
    chunks = std::min(chunks, std::max<std::int64_t>(1, width / kOverlapFeatureGranule));
    float* row = out.f32();
    for (std::int64_t j = 0; j < chunks; ++j) {
      const std::int64_t c0 = chunk_begin(width, kOverlapFeatureGranule, chunks, j);
      const std::int64_t c1 = chunk_begin(width, kOverlapFeatureGranule, chunks, j + 1);
      Tensor piece = Tensor::wrap(row + c0, Shape{1, c1 - c0});
      ops::matmul(x, w.slice(0, c0, c1 - c0), piece);
      comm.progress();
      requests.push_back(comm.start_allreduce_sum(row + c0, c1 - c0));
    }
  } else {
    chunks = std::min(chunks, n);  // one chunk per row at most
    for (std::int64_t j = 0; j < chunks; ++j) {
      const std::int64_t r0 = chunk_begin(n, 1, chunks, j);
      const std::int64_t r1 = chunk_begin(n, 1, chunks, j + 1);
      Tensor piece = out.slice(0, r0, r1 - r0);
      ops::matmul(x.slice(0, r0, r1 - r0), w, piece);
      comm.progress();
      requests.push_back(comm.start_allreduce_sum(piece.f32(), piece.numel()));
    }
  }
  for (const Communicator::Request& r : requests) comm.wait(r);
}

}  // namespace

struct Model::Impl {
  Impl(ModelConfig cfg, std::int64_t max_seq_len, const RankShard& rank_shard, Communicator* c,
       Communicator* p, ShardRange stage_layers)
      : config(std::move(cfg)),
        shard(rank_shard),
        comm(c),
        pipe(p),
        layer_range(stage_layers),
        dims(scratch_dims(config, shard)),
        cache(layer_range.size(), max_seq_len, shard.kv_heads.size(), config.head_dim),
        arena(model_detail::scratch_bytes(dims, max_seq_len)),
        attention_scale(config.attention_scale()) {}

  ModelConfig config;  ///< the whole model's
  RankShard shard;
  Communicator* comm;  ///< the tensor group; nullptr without tensor parallelism
  Communicator* pipe;  ///< the pipeline group; nullptr without pipeline parallelism
  ShardRange layer_range;  ///< the layers this stage runs
  bool first_stage() const { return pipe == nullptr || pipe->rank() == 0; }
  bool last_stage() const { return pipe == nullptr || pipe->rank() == pipe->size() - 1; }
  /// set_pipeline_microbatches' m; 1 is off.
  int microbatches = 1;
  model_detail::ScratchDims dims;
  /// allgatherv's layout of the logits: rank r's vocabulary rows.
  std::vector<std::int64_t> vocab_counts, vocab_displs;
  Tensor embed_tokens;  ///< [vocab, hidden]; empty on a stage that needs none
  std::vector<LayerWeights> layers;  ///< layer_range's, in order
  Tensor final_norm;  ///< [hidden]; the last stage's only
  /// [vocab_shard, hidden]; when tied, the embed_tokens handle itself, or a
  /// view of its rows for a tensor-parallel shard
  Tensor lm_head;
  KVCache cache;
  Arena arena;
  float attention_scale;
  Model::HiddenStateHook hook;
  /// set_overlap_chunks' k; 1 is off.
  int overlap_chunks = 1;
  /// The overlapped path's in-flight allreduces, reserved by
  /// set_overlap_chunks for the most chunks a pass can cut.
  std::vector<Communicator::Request> requests;
};

Model::Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len)
    : Model(std::move(cfg), std::move(weights), max_seq_len, nullptr, nullptr) {}

Model::Model(ModelConfig cfg, Weights shard, std::int64_t max_seq_len, Communicator& comm)
    : Model(std::move(cfg), std::move(shard), max_seq_len, &comm, nullptr) {}

Model::Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len, ParallelGroups groups)
    : Model(std::move(cfg), std::move(weights), max_seq_len, groups.tensor, groups.pipeline) {}

Model::Model(ModelConfig cfg, Weights weights, std::int64_t max_seq_len, Communicator* comm,
             Communicator* pipe) {
  check_config(cfg);
  const std::int64_t seq_len = checked_max_seq_len(cfg, max_seq_len);
  RankShard shard = whole_model(cfg);
  if (comm != nullptr) {
    const std::vector<RankShard> plan = plan_tensor_parallel(cfg, comm->size());
    shard = plan[static_cast<std::size_t>(comm->rank())];
  }
  ShardRange layer_range{0, cfg.num_hidden_layers};
  bool first = true, last = true;
  if (pipe != nullptr) {
    layer_range = plan_pipeline(cfg, pipe->size())[static_cast<std::size_t>(pipe->rank())];
    first = pipe->rank() == 0;
    last = pipe->rank() == pipe->size() - 1;
  }
  const ModelConfig local = shard_config(cfg, shard);

  // Every tensor is checked before the cache and the arena are allocated, so
  // a bad checkpoint fails before claiming any more memory. A shard's layer
  // tensors are those of the model `local` describes.
  const std::int64_t hidden = cfg.hidden_size;
  const std::int64_t inter = local.intermediate_size;
  constexpr Stored kWeight = Stored::kWeight;
  TensorBinder bind(weights);
  // A pipeline stage holds the embedding to embed (stage 0) or as its tied
  // LM head (the last stage), the final norm and LM head on the last stage,
  // and its own layers.
  Tensor embed_tokens;
  if (first || (last && cfg.tie_word_embeddings)) {
    embed_tokens = bind.require("model.embed_tokens.weight", Shape{cfg.vocab_size, hidden}, kWeight);
  }
  std::vector<LayerWeights> layers(static_cast<std::size_t>(layer_range.size()));
  for (std::int64_t i = layer_range.begin; i < layer_range.end; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    LayerWeights& lw = layers[static_cast<std::size_t>(i - layer_range.begin)];
    lw.input_norm = bind.require(p + "input_layernorm.weight", Shape{hidden});
    lw.q_proj = bind.require(p + "self_attn.q_proj.weight", Shape{local.q_dim(), hidden}, kWeight);
    lw.k_proj = bind.require(p + "self_attn.k_proj.weight", Shape{local.kv_dim(), hidden}, kWeight);
    lw.v_proj = bind.require(p + "self_attn.v_proj.weight", Shape{local.kv_dim(), hidden}, kWeight);
    lw.o_proj = bind.require(p + "self_attn.o_proj.weight", Shape{hidden, local.q_dim()}, kWeight);
    lw.post_norm = bind.require(p + "post_attention_layernorm.weight", Shape{hidden});
    lw.gate_proj = bind.require(p + "mlp.gate_proj.weight", Shape{inter, hidden}, kWeight);
    lw.up_proj = bind.require(p + "mlp.up_proj.weight", Shape{inter, hidden}, kWeight);
    lw.down_proj = bind.require(p + "mlp.down_proj.weight", Shape{hidden, inter}, kWeight);
  }
  Tensor final_norm;
  if (last) final_norm = bind.require("model.norm.weight", Shape{hidden});

  // Tied embeddings: the LM head IS embed_tokens — the same handle, never a
  // copy. A tied checkpoint may still carry an lm_head.weight (some exporters
  // write the shared matrix twice). transformers would quietly ignore it; we
  // accept it only if it is bit for bit embed_tokens, in the same dtype
  // (convert_weights_bf16 and quantize_weights_q8_0 convert both, to the same
  // bytes), because anything else means the config and the checkpoint
  // disagree about the model, and picking either one silently computes
  // plausible but wrong logits. An accepted copy is dropped with the rest of `weights` when the
  // constructor returns.
  //
  // A tensor-parallel shard holds the LM head's vocabulary rows only: an
  // untied lm_head.weight is already cut to them (shard_weights), and a tied
  // one is a view of those rows of the replicated embedding.
  Tensor lm_head;
  const std::string lm_head_name = "lm_head.weight";
  const Shape lm_head_shape{shard.vocab.size(), hidden};
  if (!last) {
    // No LM head here; a stray lm_head.weight is left for reject_unused.
  } else if (!cfg.tie_word_embeddings) {
    lm_head = bind.require(lm_head_name, lm_head_shape, kWeight);
  } else {
    lm_head = shard.vocab.size() == cfg.vocab_size
                  ? embed_tokens
                  : embed_tokens.slice(0, shard.vocab.begin, shard.vocab.size());
    if (const Tensor* extra = weights.find(lm_head_name)) {
      TensorBinder::check(lm_head_name, *extra, lm_head_shape, kWeight);
      if (extra->dtype() != embed_tokens.dtype()) {
        fail("tie_word_embeddings is true, but the checkpoint's lm_head.weight is " +
             std::string(dtype_name(extra->dtype())) + " and model.embed_tokens.weight " +
             dtype_name(embed_tokens.dtype()));
      }
      if (extra->data() != lm_head.data() &&
          std::memcmp(extra->data(), lm_head.data(), lm_head.nbytes()) != 0) {
        fail("tie_word_embeddings is true, but the checkpoint's lm_head.weight differs from "
             "model.embed_tokens.weight; the config and the checkpoint disagree");
      }
      bind.mark_used(lm_head_name);
    }
  }

  // A tensor the model does not use is an error, not something to skip: the
  // likeliest cause is a config that describes a different model than the
  // checkpoint (a 32-layer checkpoint read as 30 layers runs, and produces
  // fluent garbage). That includes derived buffers some exporters save, such
  // as rotary_emb.inv_freq — this engine computes RoPE from rope_theta.
  bind.reject_unused();

  impl_ = std::make_unique<Impl>(std::move(cfg), seq_len, shard, comm, pipe, layer_range);
  if (comm != nullptr) {
    for (const RankShard& r : plan_tensor_parallel(impl_->config, comm->size())) {
      impl_->vocab_counts.push_back(r.vocab.size());
      impl_->vocab_displs.push_back(r.vocab.begin);
    }
  }
  impl_->embed_tokens = std::move(embed_tokens);
  impl_->layers = std::move(layers);
  impl_->final_norm = std::move(final_norm);
  impl_->lm_head = std::move(lm_head);
}

Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

namespace {

/// The tensors convert_weights_bf16 and quantize_weights_q8_0 replace, in the
/// order they check them: the embedding, each layer's seven projections, then
/// lm_head.weight. Untied, lm_head is required; tied, a stray copy is
/// converted too, so the constructor still finds it equal to the converted
/// embed_tokens.
///
/// A pipeline stage's weights (stage_weights) hold some layers only, and the
/// embedding only where the stage uses it: when the weights hold no layer at
/// all of some index (no input_layernorm), or no embedding but some layer,
/// those are skipped, and so is an untied LM head without the final norm. A
/// layer that is there in part is still checked whole.
std::vector<std::string> replaced_weight_names(const Weights& weights, const ModelConfig& cfg) {
  std::vector<std::string> names;
  bool any_layer = false;
  for (std::int64_t i = 0; i < cfg.num_hidden_layers && !any_layer; ++i) {
    any_layer = weights.has("model.layers." + std::to_string(i) + ".input_layernorm.weight");
  }
  if (!any_layer || weights.has("model.embed_tokens.weight")) {
    names.push_back("model.embed_tokens.weight");
  }
  for (std::int64_t i = 0; i < cfg.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    if (any_layer && !weights.has(p + "input_layernorm.weight")) continue;
    for (const char* proj : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
      names.push_back(p + proj + ".weight");
    }
  }
  // Untied, the LM head is required where the final norm is: everywhere but
  // a pipeline stage before the last.
  if ((!cfg.tie_word_embeddings && weights.has("model.norm.weight")) ||
      weights.has("lm_head.weight")) {
    names.push_back("lm_head.weight");
  }
  // A missing tensor is reported before anything is replaced.
  for (const std::string& name : names) weights.get(name);
  return names;
}

}  // namespace

void convert_weights_bf16(Weights& weights, const ModelConfig& cfg) {
  const std::vector<std::string> names = replaced_weight_names(weights, cfg);
  // Every tensor is checked before the first is replaced, so a checkpoint
  // bf16 cannot hold is left exactly as it was.
  for (const std::string& name : names) {
    bool exact = false;
    try {
      exact = bf16_exact(weights.get(name));
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument("convert_weights_bf16: tensor '" + name + "': " + e.what());
    }
    if (!exact) {
      throw std::invalid_argument("convert_weights_bf16: tensor '" + name +
                                  "' is not exact in bf16");
    }
  }
  // Each replace() drops that tensor's F32 storage, so the weights never take
  // more than the F32 checkpoint plus one BF16 tensor.
  for (const std::string& name : names) weights.replace(name, convert_to_bf16(weights.get(name)));
}

void quantize_weights_q8_0(Weights& weights, const ModelConfig& cfg) {
  for (const std::string& name : replaced_weight_names(weights, cfg)) {
    Tensor quantized;
    try {
      quantized = quantize_q8_0(weights.get(name));
    } catch (const std::invalid_argument& e) {
      throw std::invalid_argument("quantize_weights_q8_0: tensor '" + name + "': " + e.what());
    }
    // Drops the F32 storage now, so the peak stays at the F32 checkpoint plus
    // one Q8_0 tensor.
    weights.replace(name, std::move(quantized));
  }
}

Model Model::from_dir(const std::filesystem::path& model_dir, std::int64_t max_seq_len,
                      DType weight_dtype) {
  if (weight_dtype != DType::F32 && weight_dtype != DType::BF16 && weight_dtype != DType::Q8_0) {
    bad_argument("from_dir: weight_dtype must be f32, bf16 or q8_0, got " +
                 std::string(dtype_name(weight_dtype)));
  }
  ModelConfig cfg = ModelConfig::from_json_file(model_dir / "config.json");
  check_config(cfg);
  // A bad argument should not wait on reading the weights.
  checked_max_seq_len(cfg, max_seq_len);
  Weights weights = load_checkpoint(model_dir);
  if (weight_dtype == DType::BF16) convert_weights_bf16(weights, cfg);
  if (weight_dtype == DType::Q8_0) quantize_weights_q8_0(weights, cfg);
  return Model(std::move(cfg), std::move(weights), max_seq_len);
}

Model Model::from_dir(const std::filesystem::path& model_dir, std::int64_t max_seq_len,
                      DType weight_dtype, Communicator& comm) {
  if (weight_dtype != DType::F32 && weight_dtype != DType::BF16 && weight_dtype != DType::Q8_0) {
    bad_argument("from_dir: weight_dtype must be f32, bf16 or q8_0, got " +
                 std::string(dtype_name(weight_dtype)));
  }
  ModelConfig cfg = ModelConfig::from_json_file(model_dir / "config.json");
  check_config(cfg);
  checked_max_seq_len(cfg, max_seq_len);
  // Planned before the read too, so a world size the model cannot split
  // fails at once.
  const RankShard shard =
      plan_tensor_parallel(cfg, comm.size())[static_cast<std::size_t>(comm.rank())];
  Weights weights = shard_weights(load_checkpoint(model_dir), cfg, shard);
  // Converting the shard gives the bytes converting the whole checkpoint
  // would, sliced, when the cuts fall on Q8_0 blocks (parallel.h); bf16
  // still refuses a value it cannot hold.
  if (weight_dtype == DType::BF16) convert_weights_bf16(weights, cfg);
  if (weight_dtype == DType::Q8_0) quantize_weights_q8_0(weights, cfg);
  return Model(std::move(cfg), std::move(weights), max_seq_len, comm);
}

Model Model::from_dir(const std::filesystem::path& model_dir, std::int64_t max_seq_len,
                      DType weight_dtype, ParallelGroups groups) {
  if (weight_dtype != DType::F32 && weight_dtype != DType::BF16 && weight_dtype != DType::Q8_0) {
    bad_argument("from_dir: weight_dtype must be f32, bf16 or q8_0, got " +
                 std::string(dtype_name(weight_dtype)));
  }
  ModelConfig cfg = ModelConfig::from_json_file(model_dir / "config.json");
  check_config(cfg);
  checked_max_seq_len(cfg, max_seq_len);
  // Both plans before the read, so a grid the model cannot split fails at once.
  RankShard shard = whole_model(cfg);
  if (groups.tensor != nullptr) {
    shard = plan_tensor_parallel(cfg, groups.tensor->size())[static_cast<std::size_t>(
        groups.tensor->rank())];
  }
  Weights weights = load_checkpoint(model_dir);
  if (groups.pipeline != nullptr) {
    const int stage = groups.pipeline->rank();
    const int stages = groups.pipeline->size();
    weights = stage_weights(weights, cfg,
                            plan_pipeline(cfg, stages)[static_cast<std::size_t>(stage)], stage,
                            stages);
  }
  if (groups.tensor != nullptr) weights = shard_weights(weights, cfg, shard);
  if (weight_dtype == DType::BF16) convert_weights_bf16(weights, cfg);
  if (weight_dtype == DType::Q8_0) quantize_weights_q8_0(weights, cfg);
  return Model(std::move(cfg), std::move(weights), max_seq_len, groups);
}

std::span<const float> Model::forward(std::span<const std::int32_t> tokens, std::int64_t start_pos) {
  Impl& m = *impl_;
  const ModelConfig& cfg = m.config;
  KVCache& cache = m.cache;

  // Every argument is checked before anything is written, so a rejected call
  // leaves the cache and the previous call's logits exactly as they were.
  const auto n = static_cast<std::int64_t>(tokens.size());
  if (n == 0) bad_argument("forward: tokens is empty");
  for (std::size_t t = 0; t < tokens.size(); ++t) {
    if (tokens[t] < 0 || tokens[t] >= cfg.vocab_size) {
      bad_argument("forward: token id " + std::to_string(tokens[t]) + " at index " +
                   std::to_string(t) + " is outside [0, " + std::to_string(cfg.vocab_size) + ")");
    }
  }
  if (start_pos < 0) bad_argument("forward: start_pos " + std::to_string(start_pos) + " is negative");
  // Attention reads every position before start_pos, so they must all have
  // been written. Starting earlier is fine: it overwrites from start_pos on.
  if (start_pos > cache.seq_len()) {
    bad_argument("forward: start_pos " + std::to_string(start_pos) + " is past the " +
                 std::to_string(cache.seq_len()) +
                 " cached positions, so the positions in between were never written");
  }
  if (n > cache.max_seq_len() - start_pos) {
    bad_argument("forward: start_pos " + std::to_string(start_pos) + " + " + std::to_string(n) +
                 " tokens exceeds the KV cache's " + std::to_string(cache.max_seq_len()) +
                 " positions");
  }

  // A rewind overwrites positions the cache still claims, layer by layer. If
  // the pass throws half way (the hook, an allocation, a communicator), the
  // layers disagree about them, so stop claiming them first: the cache is
  // then shorter, but valid.
  if (start_pos < cache.seq_len()) cache.set_seq_len(start_pos);

  m.arena.reset();
  model_detail::Scratch s = model_detail::carve(m.arena, m.dims, n);
  for (std::int64_t t = 0; t < n; ++t) s.positions[t] = start_pos + t;

  const std::int64_t n_layers = cfg.num_hidden_layers;
  // This rank's heads: all of them without tensor parallelism.
  const std::int64_t q_dim = m.shard.q_heads.size() * cfg.head_dim;
  const std::int64_t kv_heads_here = m.shard.kv_heads.size();
  // A row-parallel projection's output is this rank's partial sum; the
  // allreduce makes it the whole sum on every rank.
  const auto reduce = [&](Tensor& t) {
    if (m.comm != nullptr) m.comm->allreduce_sum(t.f32(), t.numel());
  };
  // out = in · wᵀ, reduced: one matmul and one blocking allreduce, unless
  // overlap is on for a tensor-parallel model.
  const auto row_parallel = [&](const Tensor& in, const Tensor& w, Tensor& out) {
    if (m.comm != nullptr && m.overlap_chunks > 1) {
      row_parallel_overlapped(in, w, out, m.overlap_chunks, *m.comm, m.requests);
      return;
    }
    ops::matmul(in, w, out);
    reduce(out);
  };

  // Rows [r0, r1) of the pass through this stage's layers: the whole pass
  // without micro-batches, one micro-batch with them. Each buffer is the
  // same rows of the pass's scratch, so a micro-batch computes what a
  // forward() of just those tokens at start_pos + r0 would.
  const auto run_layers = [&](std::int64_t r0, std::int64_t r1) {
    const std::int64_t rows = r1 - r0;
    const std::int64_t pos0 = start_pos + r0;
    const std::int64_t len = start_pos + r1;
    const std::span<const std::int64_t> positions(s.positions + r0, static_cast<std::size_t>(rows));
    Tensor h = s.h.slice(0, r0, rows);
    Tensor x = s.x.slice(0, r0, rows);
    Tensor q = s.q.slice(0, r0, rows);
    Tensor attn = s.attn.slice(0, r0, rows);
    Tensor gate = s.gate.slice(0, r0, rows);
    Tensor up = s.up.slice(0, r0, rows);
    const Shape kv_rows{rows, kv_heads_here * cfg.head_dim};
    const Shape kv_heads{rows, kv_heads_here, cfg.head_dim};
    // matmul sees q and the attention output as [rows, n_heads * head_dim].
    Tensor q_rows = q.reshape(Shape{rows, q_dim});
    const Tensor attn_rows = attn.reshape(Shape{rows, q_dim});
    for (std::int64_t l = m.layer_range.begin; l < m.layer_range.end; ++l) {
      // The input to layer l; for l = 0 that is the embedding output.
      if (m.hook) m.hook(l, h);
      const std::int64_t cl = l - m.layer_range.begin;  // this stage's cache layer
      const LayerWeights& lw = m.layers[static_cast<std::size_t>(cl)];

      // ---- attention block ----
      ops::rmsnorm(h, lw.input_norm, cfg.rms_norm_eps, x);
      ops::matmul(x, lw.q_proj, q_rows);
      Tensor k_new = Tensor::wrap(cache.k_slot(cl, pos0), kv_rows);
      Tensor v_new = Tensor::wrap(cache.v_slot(cl, pos0), kv_rows);
      ops::matmul(x, lw.k_proj, k_new);
      ops::matmul(x, lw.v_proj, v_new);
      Tensor k_rot = k_new.reshape(kv_heads);
      ops::rope(q, &k_rot, positions, cfg.rope_theta);
      ops::attention(q, cache.k(cl, len), cache.v(cl, len), pos0, m.attention_scale, attn);
      row_parallel(attn_rows, lw.o_proj, x);
      ops::add(h, x, h);

      // ---- MLP block (SwiGLU) ----
      ops::rmsnorm(h, lw.post_norm, cfg.rms_norm_eps, x);
      ops::matmul(x, lw.gate_proj, gate);
      ops::matmul(x, lw.up_proj, up);
      ops::silu_mul(gate, up, gate);
      row_parallel(gate, lw.down_proj, x);
      ops::add(h, x, h);
    }
  };

  // Micro-batches only pay with a pipeline; without one a pass is one batch.
  const std::int64_t batches =
      m.pipe == nullptr ? 1 : std::min<std::int64_t>(std::max(m.microbatches, 1), n);
  const int stage = m.pipe == nullptr ? 0 : m.pipe->rank();
  for (std::int64_t j = 0; j < batches; ++j) {
    const std::int64_t r0 = chunk_begin(n, 1, batches, j);
    const std::int64_t r1 = chunk_begin(n, 1, batches, j + 1);
    Tensor h = s.h.slice(0, r0, r1 - r0);
    if (m.first_stage()) {
      ops::embedding(m.embed_tokens, tokens.subspan(static_cast<std::size_t>(r0),
                                                    static_cast<std::size_t>(r1 - r0)),
                     h);
    } else {
      m.pipe->recv(h.f32(), h.numel(), stage - 1);
    }
    run_layers(r0, r1);
    if (!m.last_stage()) m.pipe->send(h.f32(), h.numel(), stage + 1);
  }
  cache.set_seq_len(start_pos + n);

  if (m.last_stage()) {
    // Every row is normed, because the hook sees all of them; only the last
    // row goes through the LM head.
    ops::rmsnorm(s.h, m.final_norm, cfg.rms_norm_eps, s.h);
    if (m.hook) m.hook(n_layers, s.h);
    ops::matmul(s.h.slice(0, n - 1, 1), m.lm_head, s.logits_shard);
    // A rank that holds the whole vocabulary (world 1) already has every
    // logit: its shard is the logits buffer itself, and gathering a buffer
    // into itself is an aliased send and receive, which MPI forbids.
    if (m.comm != nullptr && s.logits_shard.f32() != s.logits.f32()) {
      m.comm->allgatherv(s.logits_shard.f32(), s.logits.f32(), m.vocab_counts, m.vocab_displs);
    }
  }
  // The last stage's logits, to every stage: the same bytes on every rank.
  if (m.pipe != nullptr && m.pipe->size() > 1) {
    m.pipe->broadcast(s.logits.f32(), cfg.vocab_size * static_cast<std::int64_t>(sizeof(float)),
                      m.pipe->size() - 1);
  }
  return {s.logits.f32(), static_cast<std::size_t>(cfg.vocab_size)};
}

const ModelConfig& Model::config() const { return impl_->config; }

const RankShard& Model::shard() const { return impl_->shard; }

Communicator* Model::communicator() const { return impl_->comm; }

Communicator* Model::pipeline_communicator() const { return impl_->pipe; }

const ShardRange& Model::layers() const { return impl_->layer_range; }

void Model::set_pipeline_microbatches(int m) { impl_->microbatches = std::max(m, 1); }

int Model::pipeline_microbatches() const { return impl_->microbatches; }

KVCache& Model::kv_cache() { return impl_->cache; }

const KVCache& Model::kv_cache() const { return impl_->cache; }

void Model::reset() { impl_->cache.reset(); }

void Model::set_hidden_state_hook(HiddenStateHook hook) { impl_->hook = std::move(hook); }

void Model::set_overlap_chunks(int k) {
  Impl& m = *impl_;
  m.overlap_chunks = std::max(k, 1);
  // A pass cuts at most min(k, units) chunks: a prefill's units are its rows
  // (<= the cache's length), a decode step's whole feature granules (<=
  // hidden). Reserving that many keeps forward() off the heap.
  const std::int64_t most = std::min<std::int64_t>(
      m.overlap_chunks, std::max(m.cache.max_seq_len(), m.config.hidden_size));
  m.requests.reserve(static_cast<std::size_t>(most));
}

int Model::overlap_chunks() const { return impl_->overlap_chunks; }

}  // namespace minillm
