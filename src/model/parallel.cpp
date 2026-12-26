// Tensor-parallel planning and weight slicing (include/minillm/parallel.h).
//
// The plan is a small dynamic program over contiguous query-head ranges; the
// slicing is Tensor::slice plus copy_contiguous. Neither touches MPI.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "minillm/parallel.h"

namespace minillm {

Communicator::~Communicator() = default;

void Communicator::send(const float*, std::int64_t, int) {
  throw std::logic_error("Communicator: this communicator has no point-to-point send");
}

void Communicator::recv(float*, std::int64_t, int) {
  throw std::logic_error("Communicator: this communicator has no point-to-point recv");
}

namespace {

[[noreturn]] void bad_plan(const std::string& message) {
  throw std::invalid_argument("plan_tensor_parallel: " + message);
}

/// The KV heads query heads [a, b) read, if every one of them serves the
/// same number of the range's query heads; an empty range otherwise.
ShardRange kv_heads_of(std::int64_t a, std::int64_t b, std::int64_t group) {
  const std::int64_t first = a / group;
  const std::int64_t last = (b - 1) / group;
  if (first != last) {
    // The query heads of the first and the last group the range touches; the
    // groups in between are whole.
    const std::int64_t head_run = (first + 1) * group - a;
    const std::int64_t tail_run = b - last * group;
    const bool uniform = last == first + 1 ? head_run == tail_run
                                           : head_run == group && tail_run == group;
    if (!uniform) return {};
  }
  return {first, last + 1};
}

/// Splits `n` items in multiples of `granule` (n must be one) as evenly as
/// possible: rank r gets granules [r * units / world, (r + 1) * units / world).
std::vector<ShardRange> even_split(std::int64_t n, std::int64_t granule, int world) {
  const std::int64_t units = n / granule;
  std::vector<ShardRange> out;
  out.reserve(static_cast<std::size_t>(world));
  for (int r = 0; r < world; ++r) {
    out.push_back({r * units / world * granule, (r + 1) * units / world * granule});
  }
  return out;
}

}  // namespace

std::vector<RankShard> plan_tensor_parallel(const ModelConfig& cfg, int world) {
  cfg.validate();
  if (world < 1) bad_plan("world size must be at least 1, got " + std::to_string(world));
  const std::int64_t heads = cfg.num_attention_heads;
  const std::int64_t group = cfg.kv_group_size();
  const auto w = static_cast<std::int64_t>(world);
  const std::string layout = std::to_string(heads) + " query heads in " +
                             std::to_string(cfg.num_key_value_heads) + " KV groups of " +
                             std::to_string(group);
  if (w > heads) {
    bad_plan("cannot split " + layout + " across " + std::to_string(world) +
             " ranks: every rank needs at least one query head");
  }

  // best[i][k]: the cheapest split of query heads [0, i) into k ranges, as
  // (largest range cost, total cost), compared lexicographically. A range's
  // cost is its query heads plus the KV heads it reads: q_proj and o_proj
  // scale with the first, k_proj and v_proj with the second, each by
  // head_dim * hidden multiply-adds per token.
  struct Cost {
    std::int64_t max = std::numeric_limits<std::int64_t>::max();
    std::int64_t sum = std::numeric_limits<std::int64_t>::max();
    std::int64_t from = -1;  ///< where the last range starts; -1 if unreachable
    bool better_than(const Cost& o) const { return max != o.max ? max < o.max : sum < o.sum; }
  };
  const auto H = static_cast<std::size_t>(heads);
  const auto W = static_cast<std::size_t>(w);
  std::vector<std::vector<Cost>> best(H + 1, std::vector<Cost>(W + 1));
  best[0][0] = Cost{0, 0, 0};
  for (std::size_t k = 1; k <= W; ++k) {
    for (std::size_t i = k; i <= H; ++i) {
      for (std::size_t j = k - 1; j < i; ++j) {
        const Cost& prev = best[j][k - 1];
        if (prev.from < 0) continue;
        const ShardRange kv = kv_heads_of(static_cast<std::int64_t>(j),
                                          static_cast<std::int64_t>(i), group);
        if (kv.size() == 0) continue;
        const std::int64_t cost = static_cast<std::int64_t>(i - j) + kv.size();
        const Cost candidate{std::max(prev.max, cost), prev.sum + cost,
                             static_cast<std::int64_t>(j)};
        if (best[i][k].from < 0 || candidate.better_than(best[i][k])) best[i][k] = candidate;
      }
    }
  }
  if (best[H][W].from < 0) {
    bad_plan("cannot split " + layout + " across " + std::to_string(world) +
             " ranks so that each rank's query heads use each of its KV heads equally");
  }

  // Feature granule: whole Q8_0 blocks when the width allows, so that a
  // down_proj column slice cuts no block.
  const std::int64_t granule = cfg.intermediate_size % 32 == 0 ? 32 : 1;
  if (cfg.intermediate_size / granule < w) {
    bad_plan("intermediate_size " + std::to_string(cfg.intermediate_size) + " is too narrow for " +
             std::to_string(world) + " ranks (in multiples of " + std::to_string(granule) + ")");
  }
  if (cfg.vocab_size < w) {
    bad_plan("vocab_size " + std::to_string(cfg.vocab_size) + " is smaller than the " +
             std::to_string(world) + " ranks");
  }
  const std::vector<ShardRange> ffn = even_split(cfg.intermediate_size, granule, world);
  const std::vector<ShardRange> vocab = even_split(cfg.vocab_size, 1, world);

  std::vector<RankShard> plan(W);
  std::size_t end = H;
  for (std::size_t k = W; k >= 1; --k) {
    const auto begin = static_cast<std::size_t>(best[end][k].from);
    RankShard& s = plan[k - 1];
    s.q_heads = {static_cast<std::int64_t>(begin), static_cast<std::int64_t>(end)};
    s.kv_heads = kv_heads_of(s.q_heads.begin, s.q_heads.end, group);
    s.ffn = ffn[k - 1];
    s.vocab = vocab[k - 1];
    end = begin;
  }
  return plan;
}

ModelConfig shard_config(const ModelConfig& cfg, const RankShard& shard) {
  ModelConfig local = cfg;
  local.num_attention_heads = shard.q_heads.size();
  local.num_key_value_heads = shard.kv_heads.size();
  local.intermediate_size = shard.ffn.size();
  return local;
}

namespace {

/// Rows [begin, end) * unit of a rank-2 weight, as a new contiguous tensor.
Tensor rows(const std::string& name, const Tensor& t, ShardRange r, std::int64_t unit) {
  if (t.dtype() != DType::F32) {
    throw std::invalid_argument("shard_weights: tensor '" + name + "' is " +
                                dtype_name(t.dtype()) +
                                "; shard the F32 checkpoint, then convert the shard");
  }
  return t.slice(0, r.begin * unit, r.size() * unit).copy_contiguous();
}

/// Columns [begin, end) * unit of a rank-2 weight, as a new contiguous tensor.
Tensor columns(const std::string& name, const Tensor& t, ShardRange r, std::int64_t unit) {
  if (t.dtype() != DType::F32) {
    throw std::invalid_argument("shard_weights: tensor '" + name + "' is " +
                                dtype_name(t.dtype()) +
                                "; shard the F32 checkpoint, then convert the shard");
  }
  return t.slice(1, r.begin * unit, r.size() * unit).copy_contiguous();
}

/// Throws unless every tensor shard_weights cuts has the shape `cfg` gives
/// it. This is the only place that can tell: a slice of too large a tensor
/// has the shard's shape, so the Model constructor would accept it and
/// compute fluent garbage. A tensor that is absent is left for whoever needs
/// it to report.
void check_full_shapes(const Weights& full, const ModelConfig& cfg) {
  const auto check = [&](const std::string& name, const Shape& expected) {
    const Tensor* t = full.find(name);
    if (t == nullptr || t->shape() == expected) return;
    throw std::runtime_error("shard_weights: tensor '" + name + "' is " + dtype_name(t->dtype()) +
                             t->shape().to_string() + ", expected " + dtype_name(t->dtype()) +
                             expected.to_string());
  };
  const std::int64_t hidden = cfg.hidden_size;
  const std::int64_t inter = cfg.intermediate_size;
  for (std::int64_t i = 0; i < cfg.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    check(p + "self_attn.q_proj.weight", Shape{cfg.q_dim(), hidden});
    check(p + "self_attn.k_proj.weight", Shape{cfg.kv_dim(), hidden});
    check(p + "self_attn.v_proj.weight", Shape{cfg.kv_dim(), hidden});
    check(p + "self_attn.o_proj.weight", Shape{hidden, cfg.q_dim()});
    check(p + "mlp.gate_proj.weight", Shape{inter, hidden});
    check(p + "mlp.up_proj.weight", Shape{inter, hidden});
    check(p + "mlp.down_proj.weight", Shape{hidden, inter});
  }
  check("lm_head.weight", Shape{cfg.vocab_size, hidden});
}

}  // namespace

Weights shard_weights(const Weights& full, const ModelConfig& cfg, const RankShard& shard) {
  check_full_shapes(full, cfg);
  const std::int64_t hd = cfg.head_dim;
  Weights out;
  std::vector<std::string> sliced;
  const auto take = [&](const std::string& name, Tensor t) {
    out.insert(name, std::move(t));
    sliced.push_back(name);
  };
  for (std::int64_t i = 0; i < cfg.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    const std::string q = p + "self_attn.q_proj.weight";
    const std::string k = p + "self_attn.k_proj.weight";
    const std::string v = p + "self_attn.v_proj.weight";
    const std::string o = p + "self_attn.o_proj.weight";
    const std::string gate = p + "mlp.gate_proj.weight";
    const std::string up = p + "mlp.up_proj.weight";
    const std::string down = p + "mlp.down_proj.weight";
    if (!full.has(q)) continue;  // not this pipeline stage's layer
    take(q, rows(q, full.get(q), shard.q_heads, hd));
    take(k, rows(k, full.get(k), shard.kv_heads, hd));
    take(v, rows(v, full.get(v), shard.kv_heads, hd));
    take(o, columns(o, full.get(o), shard.q_heads, hd));
    take(gate, rows(gate, full.get(gate), shard.ffn, 1));
    take(up, rows(up, full.get(up), shard.ffn, 1));
    take(down, columns(down, full.get(down), shard.ffn, 1));
  }
  // An LM head, tied or not, is cut to the shard's vocabulary rows; a tied
  // checkpoint's stray copy too, so the constructor can still check it
  // against the embedding rows it stands for.
  if (const Tensor* head = full.find("lm_head.weight")) {
    take("lm_head.weight", rows("lm_head.weight", *head, shard.vocab, 1));
  }
  for (const std::string& name : full.names()) {
    if (!out.has(name)) out.insert(name, full.get(name));
  }
  return out;
}

std::vector<ShardRange> plan_pipeline(const ModelConfig& cfg, int stages) {
  cfg.validate();
  const std::int64_t L = cfg.num_hidden_layers;
  if (stages < 1 || stages > L) {
    throw std::invalid_argument("plan_pipeline: stages must be in [1, " + std::to_string(L) +
                                "] (num_hidden_layers), got " + std::to_string(stages));
  }
  // Weights a decode step reads, in units of one layer's projections.
  const double h = static_cast<double>(cfg.hidden_size);
  const double layer = 2.0 * h * static_cast<double>(cfg.q_dim()) +
                       2.0 * h * static_cast<double>(cfg.kv_dim()) +
                       3.0 * h * static_cast<double>(cfg.intermediate_size);
  const double head = static_cast<double>(cfg.vocab_size) * h / layer;
  const auto S = static_cast<std::size_t>(stages);
  const auto n = static_cast<std::size_t>(L);
  // best[k][e]: the least largest cost splitting layers [0, e) into k stages,
  // the k-th ending at e; from[k][e] where that stage begins.
  constexpr double kInf = 1e300;
  std::vector<std::vector<double>> best(S + 1, std::vector<double>(n + 1, kInf));
  std::vector<std::vector<std::size_t>> from(S + 1, std::vector<std::size_t>(n + 1, 0));
  best[0][0] = 0.0;
  for (std::size_t k = 1; k <= S; ++k) {
    for (std::size_t e = k; e <= n; ++e) {
      const double extra = (k == S && e == n) ? head : 0.0;
      // Later begins first, and only a strictly better cost replaces: on a
      // tie the stage stays short, so earlier stages stay large.
      for (std::size_t b = e; b-- > k - 1;) {
        if (best[k - 1][b] >= kInf) continue;
        const double c = std::max(best[k - 1][b], static_cast<double>(e - b) + extra);
        if (c < best[k][e]) {
          best[k][e] = c;
          from[k][e] = b;
        }
      }
    }
  }
  std::vector<ShardRange> plan(S);
  std::size_t end = n;
  for (std::size_t k = S; k >= 1; --k) {
    const std::size_t begin = from[k][end];
    plan[k - 1] = {static_cast<std::int64_t>(begin), static_cast<std::int64_t>(end)};
    end = begin;
  }
  return plan;
}

GridPosition grid_position(int world_rank, int tp, int stages) {
  if (tp < 1 || stages < 1 || world_rank < 0 || world_rank >= tp * stages) {
    throw std::invalid_argument("grid_position: rank " + std::to_string(world_rank) +
                                " is not in a grid of " + std::to_string(tp) + " x " +
                                std::to_string(stages) + " ranks");
  }
  return {world_rank / tp, world_rank % tp};
}

Weights stage_weights(const Weights& full, const ModelConfig& cfg, ShardRange layers, int stage,
                      int stages) {
  if (stages < 1 || stage < 0 || stage >= stages || layers.begin < 0 ||
      layers.end > cfg.num_hidden_layers || layers.size() < 1) {
    throw std::invalid_argument("stage_weights: stage " + std::to_string(stage) + " of " +
                                std::to_string(stages) + " with layers [" +
                                std::to_string(layers.begin) + ", " + std::to_string(layers.end) +
                                ") does not fit the model");
  }
  const bool first = stage == 0;
  const bool last = stage == stages - 1;
  Weights out;
  const std::string prefix = "model.layers.";
  for (const std::string& name : full.names()) {
    bool keep = false;
    if (name.compare(0, prefix.size(), prefix) == 0) {
      const std::size_t dot = name.find('.', prefix.size());
      const std::int64_t i = std::stoll(name.substr(prefix.size(), dot - prefix.size()));
      keep = i >= layers.begin && i < layers.end;
    } else if (name == "model.embed_tokens.weight") {
      keep = first || (last && cfg.tie_word_embeddings);
    } else if (name == "model.norm.weight" || name == "lm_head.weight") {
      keep = last;
    } else {
      keep = true;  // unknown: passed through, for the constructor to reject
    }
    if (keep) out.insert(name, full.get(name));
  }
  return out;
}

}  // namespace minillm
