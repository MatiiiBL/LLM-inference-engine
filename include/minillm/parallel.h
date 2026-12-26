// minillm — parallel.h
//
// Tensor parallelism across processes, Megatron-style (Shoeybi et al. 2019,
// §3). Every rank holds the whole residual stream and a slice of every layer:
//
//   attention  q/k/v_proj split by output row (column-parallel): a rank
//              projects only its query heads and the KV heads they read, so
//              its KV cache holds only those heads; o_proj split by input
//              column (row-parallel), so each rank's o_proj output is a
//              partial sum, and one allreduce per layer completes it.
//   MLP        gate/up_proj column-parallel, down_proj row-parallel, and one
//              allreduce per layer.
//   LM head    split by vocabulary row; an allgather assembles the logits.
//
// The embedding, the norms and the residual stream are replicated. A forward
// pass therefore costs 2 * num_hidden_layers allreduces of [n_tokens, hidden]
// floats plus one allgather of the vocabulary.
//
// Nothing here depends on MPI. The collectives are the Communicator
// interface, which mpi_communicator.h implements with MPI (MINILLM_MPI=ON)
// and the tests implement with threads, so the sharding is tested in every
// build.

#ifndef MINILLM_PARALLEL_H
#define MINILLM_PARALLEL_H

#include <cstdint>
#include <span>
#include <vector>

#include "minillm/config.h"
#include "minillm/loader.h"

namespace minillm {

/// The collectives the tensor-parallel forward pass needs, over a fixed group
/// of size() ranks. Collective calls must be made by every rank of the group,
/// in the same order, with matching arguments; one rank calling while another
/// does not deadlocks, as with MPI. Implementations must give every rank
/// bit-identical results, so that the replicated state never diverges.
class Communicator {
 public:
  virtual ~Communicator();

  /// This rank, in [0, size()).
  virtual int rank() const = 0;
  /// Ranks in the group, >= 1.
  virtual int size() const = 0;

  /// In place: data[i] <- the sum over ranks of data[i], for i in [0, count).
  /// Every rank ends with bit-identical values.
  virtual void allreduce_sum(float* data, std::int64_t count) = 0;

  /// Rank r contributes counts[r] floats from `send`; every rank receives all
  /// of them, rank r's at recv + displs[r]. counts and displs have size()
  /// entries; `send` and the recv ranges must not overlap.
  virtual void allgatherv(const float* send, float* recv, std::span<const std::int64_t> counts,
                          std::span<const std::int64_t> displs) = 0;

  /// Copies `bytes` bytes from rank `root`'s `data` into every other rank's.
  virtual void broadcast(void* data, std::int64_t bytes, int root) = 0;

  // ---- non-blocking allreduce ---------------------------------------------
  //
  // What Model::set_overlap_chunks (model.h) uses to reduce one chunk of a
  // projection's output while it computes the next. The defaults complete
  // the allreduce synchronously, inside start_allreduce_sum, and make wait()
  // and progress() no-ops: correct for any implementation, with no overlap.

  /// One started allreduce, as start_allreduce_sum returns it. Opaque: only
  /// the communicator that made it can interpret it.
  struct Request {
    std::int64_t id = -1;
  };

  /// Starts allreduce_sum(data, count) and may return before any data has
  /// moved. Until wait() returns for it, data[0, count) must be neither read
  /// nor written. Collective like the blocking calls: every rank starts the
  /// same allreduces, with matching counts, in the same order, and the
  /// results are bit-identical on every rank. Every request must be waited
  /// for exactly once, in the order the requests were started, before the
  /// communicator is destroyed. A blocking collective must not be made while
  /// a request is outstanding.
  virtual Request start_allreduce_sum(float* data, std::int64_t count) {
    allreduce_sum(data, count);
    return {};
  }

  /// Blocks until `request` is complete; its data then holds the sum.
  virtual void wait(Request request) { (void)request; }

  /// Lets outstanding requests advance without blocking. Some MPI
  /// implementations move a non-blocking collective forward only inside MPI
  /// calls, so a caller that computes between start and wait calls this
  /// between pieces of that work. Local: ranks need not call it alike.
  virtual void progress() {}

  // ---- point-to-point (pipeline parallelism) -------------------------------
  //
  // What a pipeline-parallel Model uses to hand hidden states from one stage
  // to the next. Not collective: the matching rank calls the other one. The
  // defaults throw std::logic_error, for a communicator that has none.

  /// Sends data[0, count) to rank `dest`. May return before `dest` receives;
  /// data may be reused once it returns.
  virtual void send(const float* data, std::int64_t count, int dest);
  /// Receives exactly `count` floats from rank `src` into data, in the order
  /// that rank sent them.
  virtual void recv(float* data, std::int64_t count, int src);
};

/// A half-open index range [begin, end).
struct ShardRange {
  std::int64_t begin = 0;
  std::int64_t end = 0;
  std::int64_t size() const { return end - begin; }
  bool operator==(const ShardRange&) const = default;
};

/// What one rank holds and computes. Head ranges count heads, not floats.
struct RankShard {
  ShardRange q_heads;   ///< query heads: rows of q_proj, columns of o_proj
  ShardRange kv_heads;  ///< the KV heads those query heads read: rows of k/v_proj, the KV cache
  ShardRange ffn;       ///< intermediate features: rows of gate/up_proj, columns of down_proj
  ShardRange vocab;     ///< rows of the LM head
  bool operator==(const RankShard&) const = default;
};

/// Splits `cfg` across `world` ranks; entry r is rank r's shard.
///
/// Query heads go to ranks in contiguous ranges. A rank's range may cover
/// whole GQA groups or part of one, but every KV head it touches must serve
/// the same number of its query heads, so that its slice is itself a valid
/// GQA layer (ops::attention maps query head h to KV head h / group). A KV
/// head whose group is split between ranks is held by each of them: its
/// k/v_proj rows are computed twice and cached twice. Among the partitions
/// that qualify, the plan minimizes the largest per-rank cost (query heads +
/// KV heads, in proportion to the projection work), then the total, so KV
/// heads are replicated only where balance needs it. Example: SmolLM2's 9
/// query heads in 3 groups of 3 split 3+6 across 2 ranks (no 5+4 split keeps
/// each rank a valid GQA layer; the tie with 6+3 goes to the lighter rank 0)
/// and 1+2+3+3 across 4, where ranks 0 and 1 both hold KV head 0.
///
/// The intermediate features and the vocabulary are split evenly, the
/// features in multiples of 32 when intermediate_size allows (so a Q8_0
/// down_proj slice cuts no block).
///
/// Throws std::invalid_argument if world < 1, if no partition qualifies
/// (always so for world > num_attention_heads), or if some rank would get no
/// features or no vocabulary rows. Calls cfg.validate() first.
std::vector<RankShard> plan_tensor_parallel(const ModelConfig& cfg, int world);

/// The shard as a model of its own: `cfg` with num_attention_heads,
/// num_key_value_heads and intermediate_size cut to the shard's. Every other
/// field, head_dim and vocab_size included, is unchanged, because the
/// embedding is replicated. A shard's tensors are exactly that model's,
/// except that an untied lm_head.weight holds only shard.vocab's rows.
ModelConfig shard_config(const ModelConfig& cfg, const RankShard& shard);

/// Rank `shard`'s slices of a full F32 checkpoint, as the tensor-parallel
/// Model constructor takes them: new contiguous copies of the projection
/// slices (so the full tensors can be freed) and shared handles to the
/// replicated tensors (embedding, norms). A tensor this file does not
/// recognize is passed through unchanged, for the constructor to reject.
///
/// Slicing a projection and then converting it to BF16 gives the same values
/// as converting the whole tensor and slicing that, since BF16 rounds each
/// value on its own. So does Q8_0, whose blocks run along a row in 32s, when
/// every column cut falls on a multiple of 32: down_proj's always do when
/// intermediate_size allows (the plan cuts features in 32s), o_proj's when
/// head_dim is a multiple of 32, as it is for SmolLM2 (64). Otherwise a Q8_0
/// shard can differ from the whole tensor's blocks, or fail to quantize. So
/// convert the shard, not the checkpoint.
///
/// A projection or LM head whose full shape is not the one `cfg` describes is
/// a std::runtime_error: once cut, it would look right.
///
/// Throws std::invalid_argument for a projection that is not F32, and
/// std::runtime_error (Weights::get) for a missing one.
///
/// Layers missing from `full` altogether (no q_proj) are skipped, so a
/// pipeline stage's stage_weights can be sharded too.
Weights shard_weights(const Weights& full, const ModelConfig& cfg, const RankShard& shard);

// ---- pipeline parallelism (docs/pipeline.md) -------------------------------

/// Splits the decoder layers into `stages` contiguous ranges, entry s being
/// stage s's. The cost balanced is the weights a decode step reads: one unit
/// per layer, plus the LM head (vocab_size * hidden_size weights, in units of
/// one layer's projection weights) on the last stage. Minimizes the largest
/// stage's cost; ties go to the plan whose earlier stages are larger. Every
/// stage gets at least one layer. Throws std::invalid_argument if stages < 1
/// or stages > num_hidden_layers. Calls cfg.validate() first.
std::vector<ShardRange> plan_pipeline(const ModelConfig& cfg, int stages);

/// Where a rank sits in a TP x PP grid of tp * stages ranks: world rank
/// w = stage * tp + tp_rank. The TP group is a stage's tp ranks, the PP
/// group the ranks of one tp_rank, ordered by stage.
struct GridPosition {
  int stage = 0;
  int tp_rank = 0;
  bool operator==(const GridPosition&) const = default;
};
/// Throws std::invalid_argument unless tp >= 1, stages >= 1 and rank lies
/// in [0, tp * stages).
GridPosition grid_position(int world_rank, int tp, int stages);

/// The tensors stage `stage` of `stages` (layers `layers`, as plan_pipeline
/// gives them) needs out of `full`, by handle: its layers' tensors, the
/// embedding on stage 0, and on the last stage the final norm and the LM
/// head (lm_head.weight if present, and the embedding when tied). Nothing
/// is copied. Apply it before shard_weights for TP x PP. Throws
/// std::invalid_argument for a bad range or stage.
Weights stage_weights(const Weights& full, const ModelConfig& cfg, ShardRange layers, int stage,
                      int stages);

}  // namespace minillm

#endif  // MINILLM_PARALLEL_H
