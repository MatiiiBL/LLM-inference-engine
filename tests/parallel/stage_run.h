// One rank's run of the tiny model for the pipeline tests, and the bitwise
// comparison against a reference model; shared by tests/parallel
// (test_pipeline.cpp) and tests/mpi (test_mpi_pipeline.cpp).

#ifndef MINILLM_TESTS_PARALLEL_STAGE_RUN_H
#define MINILLM_TESTS_PARALLEL_STAGE_RUN_H

#include <doctest/doctest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "minillm/model.h"
#include "minillm/parallel.h"
#include "parallel/tp_oracle.h"

namespace minillm::test {

inline const std::vector<std::int32_t> kPrompt = {3, 17, 5, 29, 11, 0, 38};
inline constexpr int kSteps = 6;
inline constexpr std::int64_t kSeq = 32;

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

inline void mix(std::uint64_t& h, const Tensor& t) {
  const auto* p = static_cast<const unsigned char*>(t.data());
  for (std::size_t i = 0; i < t.nbytes(); ++i) h = (h ^ p[i]) * 1099511628211ull;
}

/// Prefills kPrompt, then kSteps greedy decode steps. `prefill` replaces the
/// one-call prefill (to feed micro-batches by hand); it returns the logits.
inline StageRun stage_run(Model& m,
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
    const std::int32_t next = tp::argmax_of(logits);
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
inline std::function<std::span<const float>(Model&)> chunked_prefill(std::int64_t mb) {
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

inline bool same_tensor(const Tensor& a, const Tensor& b) {
  return a.shape() == b.shape() && std::memcmp(a.data(), b.data(), a.nbytes()) == 0;
}

/// `got` (one rank of a grid) bit for bit against `ref`, a run of the
/// reference model that holds every layer: the same logits and ids, the same
/// hash for every hidden state `got` saw, and its cache layers equal to
/// those layers of `ref`'s.
inline void check_same_bits(const StageRun& got, const StageRun& ref, const std::string& label) {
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

}  // namespace minillm::test

#endif  // MINILLM_TESTS_PARALLEL_STAGE_RUN_H
