// Pipeline parallelism and TP x PP without MPI (docs/pipeline.md): the
// layer plan, the grid layout, stage_weights, and the staged forward pass
// with ranks as threads (ThreadGrid in thread_group.h).
//
// What is bitwise and what is within tolerance is docs/pipeline.md's table:
//
//   * pure PP (one rank per stage), no micro-batches, against the
//     single-process model: bit for bit (every step's logits, greedy ids,
//     every hidden state, every stage's KV cache against the same layers of
//     the single-process cache), in f32, bf16 and q8_0, tied and untied;
//   * TP x PP against tensor parallelism alone at the same TP degree: bit
//     for bit; against the single-process model: tol::kMatmul, same ids;
//   * micro-batched prefill against the reference model fed the same
//     micro-batches one forward() at a time: bit for bit; against one
//     whole-prompt pass: tol::kMatmul, same ids;
//   * SmolLM2-135M at 2 stages and at 2 x 2 against the oracle, and the
//     2-stage run bit for bit against the single-process model.
//
// tests/mpi runs the same kinds of checks with one MPI process per rank.

#include <doctest/doctest.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/tolerances.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/parallel.h"
#include "parallel/thread_group.h"
#include "parallel/tiny_model.h"
#include "parallel/tp_oracle.h"

using namespace minillm;
using namespace minillm::test;
using namespace minillm::test::tp;

namespace {

/// SmolLM2-135M's layout, without reading its config.json.
ModelConfig smollm2_layout() {
  ModelConfig c;
  c.vocab_size = 49152;
  c.hidden_size = 576;
  c.intermediate_size = 1536;
  c.num_hidden_layers = 30;
  c.num_attention_heads = 9;
  c.num_key_value_heads = 3;
  c.head_dim = 64;
  c.max_position_embeddings = 2048;
  c.rms_norm_eps = 1e-5f;
  c.rope_theta = 100000.0f;
  c.tie_word_embeddings = true;
  c.model_type = "llama";
  return c;
}

bool throws_invalid_argument(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

TEST_CASE("plan_pipeline: contiguous, non-empty stages; SmolLM2's LM head weighs 8 layers") {
  const ModelConfig c = smollm2_layout();
  CHECK(plan_pipeline(c, 1) == std::vector<ShardRange>{{0, 30}});
  // 19 layers against 11 + the LM head's 8.0 layers of weights.
  CHECK(plan_pipeline(c, 2) == std::vector<ShardRange>{{0, 19}, {19, 30}});
  for (int stages = 1; stages <= 30; ++stages) {
    CAPTURE(stages);
    const std::vector<ShardRange> plan = plan_pipeline(c, stages);
    REQUIRE(plan.size() == static_cast<std::size_t>(stages));
    std::int64_t next = 0;
    for (const ShardRange& r : plan) {
      CHECK(r.begin == next);
      CHECK(r.size() >= 1);
      next = r.end;
    }
    CHECK(next == 30);
  }
  CHECK(throws_invalid_argument([&] { plan_pipeline(c, 0); }));
  CHECK(throws_invalid_argument([&] { plan_pipeline(c, 31); }));
}

TEST_CASE("plan_pipeline: the largest stage is as small as any split makes it") {
  // Brute force over every 3-stage split of a 9-layer model whose LM head
  // weighs about 2 layers.
  ModelConfig c = tiny_config(true, 9);
  c.vocab_size = 1536;  // 1536 * 64 / 49152 = 2 layers
  const std::vector<ShardRange> plan = plan_pipeline(c, 3);
  const auto cost = [&](const std::vector<std::int64_t>& sizes) {
    double worst = 0;
    for (std::size_t s = 0; s < sizes.size(); ++s) {
      worst = std::max(worst, static_cast<double>(sizes[s]) + (s + 1 == sizes.size() ? 2.0 : 0.0));
    }
    return worst;
  };
  double best = 1e9;
  for (std::int64_t a = 1; a <= 7; ++a) {
    for (std::int64_t b = 1; a + b <= 8; ++b) best = std::min(best, cost({a, b, 9 - a - b}));
  }
  CHECK(cost({plan[0].size(), plan[1].size(), plan[2].size()}) == best);
  CHECK(best == 4.0);  // e.g. 4, 4, 1 + 2
}

TEST_CASE("grid_position: stage-major, tp_rank minor") {
  CHECK(grid_position(0, 2, 2) == GridPosition{0, 0});
  CHECK(grid_position(1, 2, 2) == GridPosition{0, 1});
  CHECK(grid_position(2, 2, 2) == GridPosition{1, 0});
  CHECK(grid_position(3, 2, 2) == GridPosition{1, 1});
  CHECK(grid_position(5, 3, 2) == GridPosition{1, 2});
  CHECK(throws_invalid_argument([] { grid_position(4, 2, 2); }));
  CHECK(throws_invalid_argument([] { grid_position(0, 0, 2); }));
}

TEST_CASE("stage_weights: each stage's layers, the embedding and LM head where they are used") {
  for (const bool tied : {true, false}) {
    CAPTURE(tied);
    const ModelConfig c = tiny_config(tied, 4);
    const Weights full = tiny_weights(c);
    const std::vector<ShardRange> plan = plan_pipeline(c, 3);
    for (int s = 0; s < 3; ++s) {
      CAPTURE(s);
      const Weights w = stage_weights(full, c, plan[static_cast<std::size_t>(s)], s, 3);
      for (std::int64_t l = 0; l < 4; ++l) {
        const bool mine = l >= plan[static_cast<std::size_t>(s)].begin &&
                          l < plan[static_cast<std::size_t>(s)].end;
        CHECK(w.has("model.layers." + std::to_string(l) + ".mlp.up_proj.weight") == mine);
      }
      CHECK(w.has("model.embed_tokens.weight") == (s == 0 || (s == 2 && tied)));
      CHECK(w.has("model.norm.weight") == (s == 2));
      CHECK(w.has("lm_head.weight") == (s == 2 && !tied));
      // By handle: the same storage as the checkpoint's.
      const std::string any = "model.layers." +
                              std::to_string(plan[static_cast<std::size_t>(s)].begin) +
                              ".input_layernorm.weight";
      CHECK(w.get(any).data() == full.get(any).data());
    }
    CHECK(throws_invalid_argument([&] { stage_weights(full, c, {0, 5}, 0, 2); }));
    CHECK(throws_invalid_argument([&] { stage_weights(full, c, {0, 2}, 2, 2); }));
  }
}

// ===========================================================================
// The tiny model, staged
// ===========================================================================

namespace {

const std::vector<std::int32_t> kPrompt = {3, 17, 5, 29, 11, 0, 38};
constexpr int kSteps = 6;
constexpr std::int64_t kSeq = 32;

/// One rank's run: what forward() returned at each step, a hash per hidden
/// state index over every call the hook got for it, and the cache of the
/// layers it holds.
struct StageRun {
  std::vector<std::vector<float>> logits;  ///< prefill, then each decode step
  std::vector<std::int32_t> ids;
  std::map<std::int64_t, std::uint64_t> hidden;  ///< by index, FNV-1a streamed over calls
  ShardRange layers;
  std::vector<Tensor> cache_k, cache_v;  ///< per held layer, [len, local kv, head_dim]
};

void mix(std::uint64_t& h, const Tensor& t) {
  const auto* p = static_cast<const unsigned char*>(t.data());
  for (std::size_t i = 0; i < t.nbytes(); ++i) h = (h ^ p[i]) * 1099511628211ull;
}

/// Prefills kPrompt, then kSteps greedy decode steps. `prefill` replaces the
/// one-call prefill (to feed micro-batches by hand); it returns the logits.
StageRun stage_run(Model& m,
                   const std::function<std::span<const float>(Model&)>& prefill = {}) {
  StageRun run;
  m.reset();
  m.set_hidden_state_hook([&](std::int64_t i, const Tensor& hidden) {
    auto [it, fresh] = run.hidden.emplace(i, 1469598103934665603ull);
    (void)fresh;
    mix(it->second, hidden);
  });
  std::span<const float> logits = prefill ? prefill(m) : m.forward(kPrompt, 0);
  run.logits.emplace_back(logits.begin(), logits.end());
  for (int s = 0; s < kSteps; ++s) {
    const std::int32_t next = argmax_of(logits);
    run.ids.push_back(next);
    logits = m.forward(std::span(&next, 1), m.kv_cache().seq_len());
    run.logits.emplace_back(logits.begin(), logits.end());
  }
  m.set_hidden_state_hook({});
  run.layers = m.layers();
  const std::int64_t len = m.kv_cache().seq_len();
  REQUIRE(m.kv_cache().n_layers() == m.layers().size());
  for (std::int64_t l = 0; l < m.kv_cache().n_layers(); ++l) {
    run.cache_k.push_back(m.kv_cache().k(l, len).copy_contiguous());
    run.cache_v.push_back(m.kv_cache().v(l, len).copy_contiguous());
  }
  return run;
}

/// The prefill a model with set_pipeline_microbatches(mb) computes, as
/// mb forward() calls on consecutive rows (Model's cuts: j * n / mb).
std::function<std::span<const float>(Model&)> chunked_prefill(std::int64_t mb) {
  return [mb](Model& m) {
    const auto n = static_cast<std::int64_t>(kPrompt.size());
    const std::int64_t k = std::min(mb, n);
    std::span<const float> logits;
    for (std::int64_t j = 0; j < k; ++j) {
      const std::int64_t r0 = j * n / k, r1 = (j + 1) * n / k;
      logits = m.forward(std::span(kPrompt).subspan(static_cast<std::size_t>(r0),
                                                    static_cast<std::size_t>(r1 - r0)),
                         r0);
    }
    return logits;
  };
}

bool same_tensor(const Tensor& a, const Tensor& b) {
  return a.shape() == b.shape() && std::memcmp(a.data(), b.data(), a.nbytes()) == 0;
}

/// `got` (one rank of a grid) bit for bit against `ref`, a run of the
/// reference model that holds every layer: the same logits and ids, the same
/// hash for every hidden state `got` saw, and its cache layers equal to
/// those layers of `ref`'s.
void check_same_bits(const StageRun& got, const StageRun& ref, const std::string& label) {
  CAPTURE(label);
  CHECK(got.logits == ref.logits);
  CHECK(got.ids == ref.ids);
  REQUIRE(!got.hidden.empty());
  for (const auto& [i, h] : got.hidden) {
    REQUIRE(ref.hidden.count(i) == 1);
    CHECK_MESSAGE(h == ref.hidden.at(i), "hidden state " << i);
  }
  REQUIRE(got.cache_k.size() == static_cast<std::size_t>(got.layers.size()));
  for (std::int64_t l = 0; l < got.layers.size(); ++l) {
    const auto rl = static_cast<std::size_t>(got.layers.begin + l);
    CHECK_MESSAGE(same_tensor(got.cache_k[static_cast<std::size_t>(l)], ref.cache_k[rl]),
                  "cached keys of layer " << rl);
    CHECK_MESSAGE(same_tensor(got.cache_v[static_cast<std::size_t>(l)], ref.cache_v[rl]),
                  "cached values of layer " << rl);
  }
}

/// Every rank of a tp x stages grid of the tiny model, with micro-batches mb.
std::vector<StageRun> grid_run(const ModelConfig& c, const Weights& full, DType dtype, int tp,
                               int stages, int mb = 1) {
  const std::vector<ShardRange> layers = plan_pipeline(c, stages);
  const std::vector<RankShard> shards = plan_tensor_parallel(c, tp);
  ThreadGrid grid(tp, stages);
  std::vector<StageRun> runs(static_cast<std::size_t>(grid.size()));
  grid.run([&](int rank) {
    const GridPosition at = grid_position(rank, tp, stages);
    Weights w = stage_weights(full, c, layers[static_cast<std::size_t>(at.stage)], at.stage, stages);
    Communicator* tensor = tp > 1 ? &grid.tensor(rank) : nullptr;
    if (tensor != nullptr) w = shard_weights(w, c, shards[static_cast<std::size_t>(at.tp_rank)]);
    Model m(c, converted(w, c, dtype), kSeq, ParallelGroups{tensor, &grid.pipeline(rank)});
    m.set_pipeline_microbatches(mb);
    CHECK(m.layers() == layers[static_cast<std::size_t>(at.stage)]);
    runs[static_cast<std::size_t>(rank)] = stage_run(m);
  });
  return runs;
}

/// Every rank of tensor parallelism alone at tp ranks, the prefill fed by
/// `prefill` if given.
std::vector<StageRun> tp_run(const ModelConfig& c, const Weights& full, DType dtype, int tp,
                             const std::function<std::span<const float>(Model&)>& prefill = {}) {
  const std::vector<RankShard> shards = plan_tensor_parallel(c, tp);
  ThreadGroup group(tp);
  std::vector<StageRun> runs(static_cast<std::size_t>(tp));
  group.run([&](int rank) {
    const auto r = static_cast<std::size_t>(rank);
    Model m(c, converted_shard(full, c, shards[r], dtype), kSeq, group.comm(rank));
    runs[r] = stage_run(m, prefill);
  });
  return runs;
}

StageRun single_run(const ModelConfig& c, const Weights& full, DType dtype,
                    const std::function<std::span<const float>(Model&)>& prefill = {}) {
  Model m(c, converted(full, c, dtype), kSeq);
  return stage_run(m, prefill);
}

std::string grid_label(DType dtype, bool tied, int tp, int stages, int rank) {
  return std::string(dtype_name(dtype)) + (tied ? " tied" : " untied") + " grid " +
         std::to_string(tp) + "x" + std::to_string(stages) + " rank " + std::to_string(rank);
}

}  // namespace

TEST_CASE("pipeline, ranks as threads: 1-4 stages match the single-process model bit for bit") {
  for (const bool tied : {true, false}) {
    const ModelConfig c = tiny_config(tied, 4);
    const Weights full = tiny_weights(c);
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      const StageRun ref = single_run(c, full, dtype);
      for (int stages = 1; stages <= 4; ++stages) {
        const std::vector<StageRun> runs = grid_run(c, full, dtype, 1, stages);
        for (int r = 0; r < stages; ++r) {
          check_same_bits(runs[static_cast<std::size_t>(r)], ref,
                          grid_label(dtype, tied, 1, stages, r));
        }
      }
    }
  }
}

TEST_CASE("TP x PP, ranks as threads: bitwise against TP alone, within tolerance of one process") {
  for (const bool tied : {true, false}) {
    const ModelConfig c = tiny_config(tied, 4);
    const Weights full = tiny_weights(c);
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      const StageRun single = single_run(c, full, dtype);
      for (const int tp : {2, 3}) {
        const std::vector<StageRun> ref = tp_run(c, full, dtype, tp);
        for (const int stages : {2, 3}) {
          if (kTsan && (tp == 3 || stages == 3)) continue;  // 9 threads under TSan: too slow
          const std::vector<StageRun> runs = grid_run(c, full, dtype, tp, stages);
          for (int r = 0; r < tp * stages; ++r) {
            const std::string label = grid_label(dtype, tied, tp, stages, r);
            const StageRun& got = runs[static_cast<std::size_t>(r)];
            check_same_bits(got, ref[static_cast<std::size_t>(grid_position(r, tp, stages).tp_rank)],
                            label);
            for (std::size_t s = 0; s < got.logits.size(); ++s) {
              assert_allclose(got.logits[s], single.logits[s], tol::kMatmul,
                              label + " logits at step " + std::to_string(s) + " vs one process");
            }
            CHECK(got.ids == single.ids);
          }
        }
      }
    }
  }
}

TEST_CASE("pipeline micro-batches: bitwise against the same micro-batches fed by hand") {
  const ModelConfig c = tiny_config(true, 4);
  const Weights full = tiny_weights(c);
  for (const DType dtype : {DType::F32, DType::Q8_0}) {
    const StageRun whole = single_run(c, full, dtype);
    for (const int mb : {2, 3, 7, 20}) {
      CAPTURE(mb);
      const StageRun by_hand = single_run(c, full, dtype, chunked_prefill(mb));
      const std::vector<StageRun> tp_by_hand = tp_run(c, full, dtype, 2, chunked_prefill(mb));
      for (const auto& [tp, stages] : {std::pair{1, 2}, std::pair{1, 4}, std::pair{2, 2}}) {
        const std::vector<StageRun> runs = grid_run(c, full, dtype, tp, stages, mb);
        for (int r = 0; r < tp * stages; ++r) {
          const std::string label = grid_label(dtype, true, tp, stages, r) + " mb " +
                                    std::to_string(mb);
          const StageRun& got = runs[static_cast<std::size_t>(r)];
          check_same_bits(got,
                          tp == 1 ? by_hand
                                  : tp_by_hand[static_cast<std::size_t>(
                                        grid_position(r, tp, stages).tp_rank)],
                          label);
          for (std::size_t s = 0; s < got.logits.size(); ++s) {
            assert_allclose(got.logits[s], whole.logits[s], tol::kMatmul,
                            label + " logits at step " + std::to_string(s) + " vs a whole prefill");
          }
          CHECK(got.ids == whole.ids);
        }
      }
    }
  }
}

TEST_CASE("pipeline: forward() rejects bad arguments on every rank, before any message") {
  const ModelConfig c = tiny_config(true, 4);
  const Weights full = tiny_weights(c);
  const std::vector<ShardRange> layers = plan_pipeline(c, 2);
  ThreadGrid grid(1, 2);
  grid.run([&](int rank) {
    Model m(c, stage_weights(full, c, layers[static_cast<std::size_t>(rank)], rank, 2), kSeq,
            ParallelGroups{nullptr, &grid.pipeline(rank)});
    const std::vector<std::int32_t> bad = {1, 40};
    CHECK_THROWS_AS(m.forward(bad, 0), std::invalid_argument);
    CHECK_THROWS_AS(m.forward(kPrompt, 1), std::invalid_argument);
    // The pipeline still works afterwards.
    const std::span<const float> logits = m.forward(kPrompt, 0);
    CHECK(logits.size() == static_cast<std::size_t>(c.vocab_size));
  });
}

TEST_CASE("pipeline: a stage given another stage's tensors is rejected, naming one") {
  const ModelConfig c = tiny_config(true, 4);
  const Weights full = tiny_weights(c);
  ThreadGrid grid(1, 2);
  CHECK_THROWS_WITH_AS(grid.run([&](int rank) {
    // Every rank gets the whole checkpoint: no stage uses all of it.
    Model m(c, full, kSeq, ParallelGroups{nullptr, &grid.pipeline(rank)});
  }),
                       doctest::Contains("unexpected tensor"), std::runtime_error);
}

TEST_CASE("ThreadGrid: a rank that throws aborts the others' receives instead of hanging") {
  ThreadGrid grid(2, 2);
  CHECK_THROWS_WITH_AS(grid.run([&](int rank) {
    if (rank == 3) throw std::runtime_error("rank 3 fails");
    float x = 0;
    if (rank == 1) grid.pipeline(rank).recv(&x, 1, 1);  // stage 1's tp_rank 1 never sends
    grid.tensor(rank).allreduce_sum(&x, 1);
  }),
                       "rank 3 fails", std::runtime_error);
}

// ===========================================================================
// SmolLM2-135M against the oracle
// ===========================================================================

namespace {

std::vector<std::string> stage_workload_files(const Format& format) {
  std::vector<std::string> files;
  for (const int p : prompts_to_check()) {
    for (const std::string& f : prompt_files(p, format.section)) files.push_back(f);
  }
  return files;
}

/// Every rank of a tp x stages grid of SmolLM2 against the oracle.
std::vector<StageResults> check_smollm2_grid(const Format& format, int tp, int stages) {
  ThreadGrid grid(tp, stages);
  std::vector<StageResults> results(static_cast<std::size_t>(grid.size()));
  grid.run([&](int rank) {
    Model m = smollm2_grid_rank(format, tp > 1 ? &grid.tensor(rank) : nullptr,
                                grid.pipeline(rank));
    results[static_cast<std::size_t>(rank)] = run_stage_workload(m, format);
  });
  for (int rank = 0; rank < grid.size(); ++rank) {
    const StageResults& r = results[static_cast<std::size_t>(rank)];
    check_stage_results(r, format,
                        "threads grid " + std::to_string(tp) + "x" + std::to_string(stages) +
                            " rank " + std::to_string(rank));
    for (std::size_t i = 0; i < r.prefills.size(); ++i) {
      CHECK(r.prefills[i].logits == results[0].prefills[i].logits);
      CHECK(r.greedy[i] == results[0].greedy[i]);
    }
  }
  return results;
}

}  // namespace

TEST_CASE("SmolLM2 pipeline (threads), f32 at 2 stages: the oracle, and the single-process bits") {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE((stage_workload_files(kF32)));
  const std::vector<StageResults> staged = check_smollm2_grid(kF32, 1, 2);
  Model single(smollm2_config(), smollm2_weights(), kMaxSeq);
  const StageResults ref = run_stage_workload(single, kF32);
  for (std::size_t s = 0; s < staged.size(); ++s) {
    for (std::size_t i = 0; i < ref.prefills.size(); ++i) {
      CAPTURE(s);
      CAPTURE(i);
      const StagePass& got = staged[s].prefills[i];
      CHECK(got.logits == ref.prefills[i].logits);
      for (const auto& [j, t] : got.hidden) {
        CHECK_MESSAGE(same_tensor(t, ref.prefills[i].hidden.at(j)), "hidden state " << j);
      }
      CHECK(staged[s].greedy[i] == ref.greedy[i]);
    }
  }
}

TEST_CASE("SmolLM2 TP x PP (threads), f32 at 2 x 2: the oracle, id for id" * doctest::skip(kTsan)) {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE((stage_workload_files(kF32)));
  check_smollm2_grid(kF32, 2, 2);
}
