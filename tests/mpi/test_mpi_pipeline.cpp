// Pipeline parallelism and TP x PP over MPI (docs/pipeline.md): one process
// per rank, the grid's two groups made with MPI_Comm_split. Part of test_mpi,
// so it runs under mpiexec at 1, 2 and 4 ranks.
//
//   * MpiCommunicator(color, key) groups and point-to-point send/recv.
//   * The tiny model at every grid the world size allows (1 x W, T x S,
//     W x 1), each rank against the reference each rank also builds: the
//     single-process model for pure PP and TP alone at the same TP degree
//     otherwise, bit for bit; prefill micro-batches (3) against the same
//     micro-batches fed by hand, bit for bit; every grid within tol::kMatmul
//     of one process, with the same greedy ids.
//   * SmolLM2-135M f32 against the oracle at 1 x 2 (np 2) and 2 x 2 (np 4):
//     every hidden state each stage sees, the logits and greedy ids id for
//     id; from_dir(..., groups) against the in-memory stage.
//
// As in test_mpi.cpp, checks run after a case's collectives.

#include <doctest/doctest.h>
#include <mpi.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/tolerances.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/mpi_communicator.h"
#include "minillm/parallel.h"
#include "parallel/stage_run.h"
#include "parallel/tiny_model.h"
#include "parallel/tp_oracle.h"

using namespace minillm;
using namespace minillm::test;
using namespace minillm::test::tp;

namespace {

int world_rank() {
  int r = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
  return r;
}

int world_size() {
  int n = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &n);
  return n;
}

/// This rank's two groups in a tp x stages grid of the whole world.
struct Grid {
  int tp, stages;
  GridPosition at;
  std::unique_ptr<MpiCommunicator> tensor;    ///< colour = stage
  std::unique_ptr<MpiCommunicator> pipeline;  ///< colour = tp_rank
  Grid(int t, int s) : tp(t), stages(s), at(grid_position(world_rank(), t, s)) {
    tensor = std::make_unique<MpiCommunicator>(at.stage, at.tp_rank);
    pipeline = std::make_unique<MpiCommunicator>(at.tp_rank, at.stage);
  }
  ParallelGroups groups() const { return {tp > 1 ? tensor.get() : nullptr, pipeline.get()}; }
  std::string label() const {
    return "grid " + std::to_string(tp) + "x" + std::to_string(stages) + " world rank " +
           std::to_string(world_rank());
  }
};

/// Every tp x stages the tiny model (4 heads, 4 layers) can run on the world.
std::vector<std::pair<int, int>> grids() {
  std::vector<std::pair<int, int>> out;
  const int w = world_size();
  for (int tp = 1; tp <= w; ++tp) {
    if (w % tp == 0 && tp <= 4 && w / tp <= 4) out.emplace_back(tp, w / tp);
  }
  return out;
}

}  // namespace

TEST_CASE("MpiCommunicator: split groups, and send/recv along a ring") {
  const int w = world_size(), r = world_rank();
  MpiCommunicator halves(r % 2, r);  // even and odd world ranks
  CHECK(halves.size() == (w + 1 - r % 2) / 2);
  CHECK(halves.rank() == r / 2);
  MpiCommunicator all(0, r);
  if (w > 1) {
    std::vector<float> out = {static_cast<float>(r), 0.5f, -1.0f};
    std::vector<float> in(3, 0.0f);
    // Even ranks send first, so the blocking calls never wait in a cycle.
    const int next = (r + 1) % w, prev = (r + w - 1) % w;
    if (r % 2 == 0) {
      all.send(out.data(), 3, next);
      all.recv(in.data(), 3, prev);
    } else {
      all.recv(in.data(), 3, prev);
      all.send(out.data(), 3, next);
    }
    CHECK(in == std::vector<float>{static_cast<float>(prev), 0.5f, -1.0f});
    CHECK(all.stats().send.calls == 1);
    CHECK(all.stats().recv.bytes == 3 * static_cast<std::int64_t>(sizeof(float)));
  }
}

TEST_CASE("MPI pipeline: the tiny model at every grid, bitwise against its reference") {
  const ModelConfig c = tiny_config(true, 4);
  const Weights full = tiny_weights(c);
  for (const DType dtype : {DType::F32, DType::Q8_0}) {
    const StageRun single = [&] {
      Model m(c, converted(full, c, dtype), kSeq);
      return stage_run(m);
    }();
    for (const auto& [tp, stages] : grids()) {
      for (const int mb : {1, 3}) {
        Grid g(tp, stages);
        const ShardRange layers =
            plan_pipeline(c, stages)[static_cast<std::size_t>(g.at.stage)];
        const RankShard shard =
            plan_tensor_parallel(c, tp)[static_cast<std::size_t>(g.at.tp_rank)];
        Weights w = stage_weights(full, c, layers, g.at.stage, stages);
        if (tp > 1) w = shard_weights(w, c, shard);
        Model m(c, converted(w, c, dtype), kSeq, g.groups());
        m.set_pipeline_microbatches(mb);
        const StageRun got = stage_run(m);
        // The reference: the same TP shard over the whole model (the
        // stage's TP group does this together), or one process; with
        // micro-batches, fed the same micro-batches by hand.
        const std::function<std::span<const float>(Model&)> prefill =
            mb > 1 ? chunked_prefill(mb) : std::function<std::span<const float>(Model&)>{};
        StageRun ref;
        if (tp > 1) {
          Model r(c, converted_shard(full, c, shard, dtype), kSeq, *g.tensor);
          ref = stage_run(r, prefill);
        } else {
          Model r(c, converted(full, c, dtype), kSeq);
          ref = stage_run(r, prefill);
        }
        const std::string label =
            g.label() + " " + dtype_name(dtype) + " mb " + std::to_string(mb);
        check_same_bits(got, ref, label);
        for (std::size_t s = 0; s < got.logits.size(); ++s) {
          assert_allclose(got.logits[s], single.logits[s], tol::kMatmul,
                          label + " logits at step " + std::to_string(s) + " vs one process");
        }
        CHECK(got.ids == single.ids);
      }
    }
  }
}

// ===========================================================================
// SmolLM2-135M against the oracle
// ===========================================================================

namespace {

void check_smollm2_grid(int tp, int stages) {
  if (skip_without_checkpoint()) return;
  std::vector<std::string> files;
  for (const int p : prompts_to_check()) {
    for (const std::string& f : prompt_files(p, kF32.section)) files.push_back(f);
  }
  MINILLM_SKIP_WITHOUT_ORACLE((files));
  Grid g(tp, stages);
  Model m = smollm2_grid_rank(kF32, g.groups().tensor, *g.pipeline);
  const StageResults results = run_stage_workload(m, kF32);
  check_stage_results(results, kF32, "MPI " + g.label());
}

}  // namespace

TEST_CASE("MPI SmolLM2 pipeline f32 at 2 stages (np 2) and 2 x 2 (np 4): the oracle, id for id") {
  if (world_size() == 2) check_smollm2_grid(1, 2);
  if (world_size() == 4) check_smollm2_grid(2, 2);
}

TEST_CASE("MPI SmolLM2 pipeline: from_dir(..., groups) loads exactly the in-memory stage") {
  if (world_size() < 2 || skip_without_checkpoint()) return;
  const int tp = world_size() == 4 ? 2 : 1;
  const int stages = world_size() / tp;
  Grid g(tp, stages);
  const std::vector<std::int32_t> ids = {504, 3458, 282, 4649, 314};
  Model loaded = Model::from_dir(models_dir() / kModel, 16, DType::F32, g.groups());
  const std::span<const float> a = loaded.forward(ids, 0);
  const std::vector<float> from_disk(a.begin(), a.end());
  Model built = smollm2_grid_rank(kF32, g.groups().tensor, *g.pipeline, 16);
  const std::span<const float> b = built.forward(ids, 0);
  CHECK(loaded.layers() == built.layers());
  CHECK(from_disk == std::vector<float>(b.begin(), b.end()));
}
