// Tensor parallelism without MPI: the plan, the weight slicing, and the
// sharded forward pass with ranks as threads (thread_group.h).
//
//   * plan_tensor_parallel: coverage, GQA validity and balance on SmolLM2's
//     layout for every world size it supports, and the errors past that.
//   * shard_weights: each slice is the right rows or columns, replicated
//     tensors are shared, and converting a shard to BF16 or Q8_0 gives the
//     bytes converting the whole tensor would, sliced.
//   * A tiny random model run at 1-4 ranks against the single-process model:
//     prefill and decode logits, greedy ids, per-rank KV caches, and
//     bit-identical replicated state across ranks; constructor and forward()
//     errors.
//   * Overlap (Model::set_overlap_chunks): K in {2, 3, 7} against the
//     non-overlapped run at 1-4 ranks in every format, prefill and decode,
//     with the group's allreduces synchronous (the Communicator defaults)
//     and deferred to wait() (which catches a buffer touched before its
//     wait); decode steps bit for bit; the calls each pass makes; K past the
//     units; K <= 1 as the default pass.
//   * SmolLM2-135M at 2 and 4 ranks (TSan: 2) against the oracle, with the
//     single-process model's tolerances: every hidden state, the logits,
//     greedy ids id for id, and each rank's slice of the KV cache.
//
// tests/mpi runs the same SmolLM2 checks with one MPI process per rank.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/tolerances.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/parallel.h"
#include "parallel/thread_group.h"
#include "parallel/tp_oracle.h"

using namespace minillm;
using namespace minillm::test;
using namespace minillm::test::tp;

namespace {

ModelConfig layout(std::int64_t heads, std::int64_t kv, std::int64_t inter = 1536,
                   std::int64_t vocab = 49152) {
  ModelConfig c;
  c.vocab_size = vocab;
  c.hidden_size = 576;
  c.intermediate_size = inter;
  c.num_hidden_layers = 2;
  c.num_attention_heads = heads;
  c.num_key_value_heads = kv;
  c.head_dim = 64;
  c.max_position_embeddings = 2048;
  c.rms_norm_eps = 1e-5f;
  c.rope_theta = 10000.0f;
  c.tie_word_embeddings = true;
  c.model_type = "llama";
  return c;
}

/// SmolLM2-135M's head layout: 9 query heads in 3 GQA groups of 3.
ModelConfig smollm2_layout() { return layout(9, 3); }

std::string describe(const std::vector<RankShard>& plan) {
  std::string s;
  for (const RankShard& r : plan) {
    if (!s.empty()) s += " | ";
    s += "q[" + std::to_string(r.q_heads.begin) + "," + std::to_string(r.q_heads.end) + ") kv[" +
         std::to_string(r.kv_heads.begin) + "," + std::to_string(r.kv_heads.end) + ") ffn " +
         std::to_string(r.ffn.size()) + " vocab " + std::to_string(r.vocab.size());
  }
  return s;
}

/// Ranges that tile [0, total) in order, none empty.
void check_tiles(const std::vector<ShardRange>& ranges, std::int64_t total, const char* what) {
  std::int64_t next = 0;
  for (const ShardRange& r : ranges) {
    CHECK_MESSAGE(r.begin == next, what);
    CHECK_MESSAGE(r.size() > 0, what);
    next = r.end;
  }
  CHECK_MESSAGE(next == total, what);
}

/// Every property a plan must have, whatever its balance.
void check_plan(const ModelConfig& c, const std::vector<RankShard>& plan, int world) {
  REQUIRE(plan.size() == static_cast<std::size_t>(world));
  std::vector<ShardRange> q, ffn, vocab;
  for (const RankShard& r : plan) {
    q.push_back(r.q_heads);
    ffn.push_back(r.ffn);
    vocab.push_back(r.vocab);
    // The KV heads are exactly those the query heads read, and each serves
    // the same number of them: the shard is a valid GQA layer.
    const std::int64_t g = c.kv_group_size();
    CHECK(r.kv_heads.begin == r.q_heads.begin / g);
    CHECK(r.kv_heads.end == (r.q_heads.end - 1) / g + 1);
    std::vector<std::int64_t> per_kv(static_cast<std::size_t>(r.kv_heads.size()), 0);
    for (std::int64_t h = r.q_heads.begin; h < r.q_heads.end; ++h) {
      ++per_kv[static_cast<std::size_t>(h / g - r.kv_heads.begin)];
    }
    CHECK(std::all_of(per_kv.begin(), per_kv.end(), [&](std::int64_t x) { return x == per_kv[0]; }));
    CHECK(shard_config(c, r).num_attention_heads % shard_config(c, r).num_key_value_heads == 0);
    if (c.intermediate_size % 32 == 0) CHECK(r.ffn.begin % 32 == 0);
  }
  check_tiles(q, c.num_attention_heads, "query heads");
  check_tiles(ffn, c.intermediate_size, "ffn");
  check_tiles(vocab, c.vocab_size, "vocab");
  // Even splits: no two ranks differ by more than one granule.
  const auto spread = [](const std::vector<ShardRange>& rs) {
    std::int64_t lo = rs[0].size(), hi = rs[0].size();
    for (const ShardRange& r : rs) {
      lo = std::min(lo, r.size());
      hi = std::max(hi, r.size());
    }
    return hi - lo;
  };
  CHECK(spread(ffn) <= (c.intermediate_size % 32 == 0 ? 32 : 1));
  CHECK(spread(vocab) <= 1);
}

std::int64_t max_cost(const std::vector<RankShard>& plan) {
  std::int64_t m = 0;
  for (const RankShard& r : plan) m = std::max(m, r.q_heads.size() + r.kv_heads.size());
  return m;
}

std::string invalid_argument_of(const ModelConfig& c, int world) {
  try {
    plan_tensor_parallel(c, world);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  FAIL_CHECK("plan_tensor_parallel(" << world << ") did not throw");
  return {};
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

}  // namespace

// ===========================================================================
// plan_tensor_parallel
// ===========================================================================

TEST_CASE("plan: one rank holds the whole model") {
  const ModelConfig c = smollm2_layout();
  const std::vector<RankShard> plan = plan_tensor_parallel(c, 1);
  REQUIRE(plan.size() == 1);
  CHECK(plan[0] == RankShard{{0, 9}, {0, 3}, {0, 1536}, {0, 49152}});
}

TEST_CASE("plan: SmolLM2's 9 query heads in 3 groups, at every world size up to 9") {
  const ModelConfig c = smollm2_layout();
  for (int world = 1; world <= 9; ++world) {
    CAPTURE(world);
    const std::vector<RankShard> plan = plan_tensor_parallel(c, world);
    check_plan(c, plan, world);
    MESSAGE("world " << world << ": " << describe(plan));
  }
  // No 5 + 4 split keeps both ranks valid GQA layers, so 2 ranks split by
  // whole groups, 3 + 6 (the tie with 6 + 3 goes to the lighter rank 0).
  const std::vector<RankShard> two = plan_tensor_parallel(c, 2);
  CHECK(two[0].q_heads == ShardRange{0, 3});
  CHECK(two[0].kv_heads == ShardRange{0, 1});
  CHECK(two[1].q_heads == ShardRange{3, 9});
  CHECK(two[1].kv_heads == ShardRange{1, 3});
  // 3 ranks: one group each, no replication.
  const std::vector<RankShard> three = plan_tensor_parallel(c, 3);
  for (int r = 0; r < 3; ++r) {
    CHECK(three[static_cast<std::size_t>(r)].q_heads == ShardRange{3 * r, 3 * r + 3});
    CHECK(three[static_cast<std::size_t>(r)].kv_heads == ShardRange{r, r + 1});
  }
  // 4 ranks: some rank has 3 query heads (9 > 4 * 2), and splitting one
  // group costs one replicated KV head, so the largest cost is 3 + 1 and the
  // total 9 query heads + 4 KV heads.
  const std::vector<RankShard> four = plan_tensor_parallel(c, 4);
  CHECK(max_cost(four) == 4);
  std::int64_t total_kv = 0;
  for (const RankShard& r : four) total_kv += r.kv_heads.size();
  CHECK(total_kv == 4);
  // The plan itself, as docs/distributed.md describes it: 1 + 2 + 3 + 3, KV
  // head 0 held by ranks 0 and 1.
  const ShardRange q4[] = {{0, 1}, {1, 3}, {3, 6}, {6, 9}};
  const ShardRange kv4[] = {{0, 1}, {0, 1}, {1, 2}, {2, 3}};
  for (std::size_t r = 0; r < 4; ++r) {
    CHECK(four[r].q_heads == q4[r]);
    CHECK(four[r].kv_heads == kv4[r]);
  }
  // 9 ranks: one query head each, its KV head held by the 3 ranks of its group.
  const std::vector<RankShard> nine = plan_tensor_parallel(c, 9);
  for (int r = 0; r < 9; ++r) {
    CHECK(nine[static_cast<std::size_t>(r)].q_heads == ShardRange{r, r + 1});
    CHECK(nine[static_cast<std::size_t>(r)].kv_heads == ShardRange{r / 3, r / 3 + 1});
  }
}

TEST_CASE("plan: whole groups when the world divides them, MHA balanced by head count") {
  // Llama-style GQA, 32 query heads in 8 groups of 4.
  const ModelConfig gqa = layout(32, 8, 4096, 32000);
  for (int world : {1, 2, 4, 8}) {
    CAPTURE(world);
    const std::vector<RankShard> plan = plan_tensor_parallel(gqa, world);
    check_plan(gqa, plan, world);
    for (const RankShard& r : plan) {
      CHECK(r.q_heads.size() == 32 / world);
      CHECK(r.kv_heads.size() == 8 / world);
    }
  }
  // 16 ranks split every group in two: 2 query heads and 1 KV head each.
  for (const RankShard& r : plan_tensor_parallel(gqa, 16)) {
    CHECK(r.q_heads.size() == 2);
    CHECK(r.kv_heads.size() == 1);
  }
  // Where the world does not divide the groups, a rank can touch three or
  // more of them, and must then hold the ones at both ends whole.
  for (int world : {3, 7}) {
    CAPTURE(world);
    check_plan(gqa, plan_tensor_parallel(gqa, world), world);
  }
  const ModelConfig fifteen = layout(15, 5);
  check_plan(fifteen, plan_tensor_parallel(fifteen, 2), 2);
  // Multi-head attention (group 1): 8 heads over 3 ranks as 3 + 3 + 2.
  const ModelConfig mha = layout(8, 8);
  const std::vector<RankShard> plan = plan_tensor_parallel(mha, 3);
  check_plan(mha, plan, 3);
  CHECK(max_cost(plan) == 6);
}

TEST_CASE("plan: features in whole Q8_0 blocks, and an uneven width split evenly") {
  const ModelConfig c = smollm2_layout();
  const std::vector<RankShard> four = plan_tensor_parallel(c, 4);
  for (const RankShard& r : four) CHECK(r.ffn.size() == 384);
  // 1536 / 32 = 48 blocks over 5 ranks: 9 or 10 blocks each.
  for (const RankShard& r : plan_tensor_parallel(c, 5)) {
    CHECK(r.ffn.size() % 32 == 0);
    CHECK((r.ffn.size() == 288 || r.ffn.size() == 320));
  }
  // A width that is not a multiple of 32 splits by single features.
  const ModelConfig odd = layout(9, 3, 1000, 1001);
  const std::vector<RankShard> plan = plan_tensor_parallel(odd, 3);
  check_plan(odd, plan, 3);
  CHECK(plan[0].ffn.size() == 333);
  CHECK(plan[2].ffn.size() == 334);
}

TEST_CASE("plan: world sizes the model cannot split are rejected, naming the layout") {
  const ModelConfig c = smollm2_layout();
  CHECK(contains(invalid_argument_of(c, 0), "world size must be at least 1, got 0"));
  CHECK(contains(invalid_argument_of(c, -2), "at least 1"));
  const std::string too_many = invalid_argument_of(c, 10);
  CHECK(contains(too_many, "9 query heads in 3 KV groups of 3"));
  CHECK(contains(too_many, "10 ranks"));
  CHECK(contains(invalid_argument_of(layout(9, 3, 64), 3), "intermediate_size 64 is too narrow"));
  CHECK(contains(invalid_argument_of(layout(9, 3, 1536, 2), 3), "vocab_size 2"));
  // An invalid config is reported by validate(), before any planning.
  ModelConfig bad = c;
  bad.num_key_value_heads = 2;
  CHECK_THROWS_AS(plan_tensor_parallel(bad, 1), std::runtime_error);
}

TEST_CASE("shard_config cuts the heads and the features, and nothing else") {
  const ModelConfig c = smollm2_layout();
  const RankShard r = plan_tensor_parallel(c, 2)[1];
  const ModelConfig local = shard_config(c, r);
  CHECK(local.num_attention_heads == 6);
  CHECK(local.num_key_value_heads == 2);
  CHECK(local.intermediate_size == 768);
  CHECK(local.head_dim == 64);
  CHECK(local.hidden_size == c.hidden_size);
  CHECK(local.vocab_size == c.vocab_size);
  CHECK(local.num_hidden_layers == c.num_hidden_layers);
  local.validate();
}

// ===========================================================================
// A tiny random model
// ===========================================================================

namespace {

/// 4 query heads in 2 groups, every row a whole number of Q8_0 blocks so
/// that every format applies: hidden 64, intermediate 128, head_dim 32.
ModelConfig tiny_config(bool tied = true) {
  ModelConfig c;
  c.vocab_size = 40;
  c.hidden_size = 64;
  c.intermediate_size = 128;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 32;
  c.max_position_embeddings = 32;
  c.rms_norm_eps = 1e-5f;
  c.rope_theta = 10000.0f;
  c.tie_word_embeddings = tied;
  c.model_type = "llama";
  return c;
}

/// Random weights for `c`, rounded to bf16 so that every format can hold
/// them: norms near 1, linear weights scaled by 1/sqrt(fan_in).
Weights tiny_weights(const ModelConfig& c, std::uint64_t seed = 7) {
  const std::int64_t h = c.hidden_size;
  std::vector<std::pair<std::string, Shape>> shapes;
  shapes.emplace_back("model.embed_tokens.weight", Shape{c.vocab_size, h});
  for (std::int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    shapes.emplace_back(p + "input_layernorm.weight", Shape{h});
    shapes.emplace_back(p + "self_attn.q_proj.weight", Shape{c.q_dim(), h});
    shapes.emplace_back(p + "self_attn.k_proj.weight", Shape{c.kv_dim(), h});
    shapes.emplace_back(p + "self_attn.v_proj.weight", Shape{c.kv_dim(), h});
    shapes.emplace_back(p + "self_attn.o_proj.weight", Shape{h, c.q_dim()});
    shapes.emplace_back(p + "post_attention_layernorm.weight", Shape{h});
    shapes.emplace_back(p + "mlp.gate_proj.weight", Shape{c.intermediate_size, h});
    shapes.emplace_back(p + "mlp.up_proj.weight", Shape{c.intermediate_size, h});
    shapes.emplace_back(p + "mlp.down_proj.weight", Shape{h, c.intermediate_size});
  }
  shapes.emplace_back("model.norm.weight", Shape{h});
  if (!c.tie_word_embeddings) shapes.emplace_back("lm_head.weight", Shape{c.vocab_size, h});

  Weights w;
  for (const auto& [name, shape] : shapes) {
    ++seed;
    if (shape.ndim() == 1) {
      w.insert(name, random_tensor_uniform(shape, seed, 0.8f, 1.2f));
      continue;
    }
    Tensor t = random_tensor(shape, seed);
    if (name != "model.embed_tokens.weight") {
      const float scale = 1.0f / std::sqrt(static_cast<float>(shape[1]));
      for (std::int64_t i = 0; i < t.numel(); ++i) t.f32()[i] *= scale;
    }
    w.insert(name, convert_to_f32(convert_to_bf16(t)));
  }
  return w;
}

/// One rank's view of a run: what forward() returned at each step, the
/// replicated state, and its KV cache.
struct TinyRun {
  std::vector<std::vector<float>> logits;  ///< prefill, then each decode step
  std::vector<std::int32_t> ids;           ///< greedy ids
  std::uint64_t hidden_fingerprint = 0;
  std::vector<Tensor> cache_k;  ///< per layer, [len, local kv, head_dim]
};

/// Prefills `prompt`, then decodes `steps` greedy tokens, one forward() each;
/// `after_prefill`, if given, runs between the two.
TinyRun tiny_run(Model& m, std::span<const std::int32_t> prompt, int steps,
                 const std::function<void()>& after_prefill = {}) {
  TinyRun run;
  std::uint64_t h = 1469598103934665603ull;
  m.set_hidden_state_hook([&](std::int64_t, const Tensor& hidden) {
    const auto* p = static_cast<const unsigned char*>(hidden.data());
    for (std::size_t i = 0; i < hidden.nbytes(); ++i) h = (h ^ p[i]) * 1099511628211ull;
  });
  std::span<const float> logits = m.forward(prompt, 0);
  run.logits.emplace_back(logits.begin(), logits.end());
  if (after_prefill) after_prefill();
  for (int s = 0; s < steps; ++s) {
    const std::int32_t next = argmax_of(logits);
    run.ids.push_back(next);
    logits = m.forward(std::span(&next, 1), m.kv_cache().seq_len());
    run.logits.emplace_back(logits.begin(), logits.end());
  }
  m.set_hidden_state_hook({});
  run.hidden_fingerprint = h;
  const std::int64_t len = m.kv_cache().seq_len();
  for (std::int64_t l = 0; l < m.config().num_hidden_layers; ++l) {
    run.cache_k.push_back(m.kv_cache().k(l, len).copy_contiguous());
  }
  return run;
}

/// Runs the tiny model at `world` ranks in `dtype` and holds every rank to
/// the single-process model on the same weights.
void check_tiny(const ModelConfig& c, int world, DType dtype) {
  const Weights full = tiny_weights(c);
  const std::vector<std::int32_t> prompt = {3, 17, 5, 29, 11, 0, 38};
  constexpr int kSteps = 6;

  Model single(c, converted(full, c, dtype), 32);
  const TinyRun expected = tiny_run(single, prompt, kSteps);

  const std::vector<RankShard> plan = plan_tensor_parallel(c, world);
  ThreadGroup group(world);
  std::vector<TinyRun> runs(static_cast<std::size_t>(world));
  std::vector<RankShard> shards(static_cast<std::size_t>(world));
  group.run([&](int rank) {
    const auto r = static_cast<std::size_t>(rank);
    Model m(c, converted_shard(full, c, plan[r], dtype), 32, group.comm(rank));
    shards[r] = m.shard();
    runs[r] = tiny_run(m, prompt, kSteps);
    CHECK(m.kv_cache().n_kv_heads() == plan[r].kv_heads.size());
  });

  const std::int64_t hd = c.head_dim;
  for (int rank = 0; rank < world; ++rank) {
    const auto r = static_cast<std::size_t>(rank);
    const TinyRun& run = runs[r];
    const std::string label = std::string(dtype_name(dtype)) + " world " + std::to_string(world) +
                              " rank " + std::to_string(rank);
    CAPTURE(label);
    CHECK(shards[r] == plan[r]);
    REQUIRE(run.logits.size() == expected.logits.size());
    for (std::size_t s = 0; s < run.logits.size(); ++s) {
      assert_allclose(run.logits[s], expected.logits[s], tol::kMatmul,
                      label + " logits at step " + std::to_string(s));
    }
    CHECK(run.ids == expected.ids);
    // Bit-identical replicated state on every rank.
    CHECK(run.hidden_fingerprint == runs[0].hidden_fingerprint);
    CHECK(run.logits == runs[0].logits);
    // This rank's cache holds the single-process cache's heads kv_heads.
    for (std::size_t l = 0; l < run.cache_k.size(); ++l) {
      const Tensor& all = expected.cache_k[l];
      const Tensor mine = all.slice(1, plan[r].kv_heads.begin, plan[r].kv_heads.size())
                              .copy_contiguous();
      CHECK(run.cache_k[l].shape() == mine.shape());
      assert_allclose(run.cache_k[l], mine, tol::kMatmul, label + " cached keys");
    }
    (void)hd;
  }
}

}  // namespace

TEST_CASE("shard_weights: each projection's rows or columns, the rest shared") {
  for (const bool tied : {true, false}) {
    CAPTURE(tied);
    const ModelConfig c = tiny_config(tied);
    const Weights full = tiny_weights(c);
    const RankShard r = plan_tensor_parallel(c, 4)[2];  // q [2,3) kv [1,2)
    REQUIRE(r.q_heads == ShardRange{2, 3});
    REQUIRE(r.kv_heads == ShardRange{1, 2});
    const Weights shard = shard_weights(full, c, r);
    CHECK(shard.size() == full.size());
    const std::int64_t hd = c.head_dim;
    const auto same_rows = [&](const std::string& name, std::int64_t begin, std::int64_t count) {
      const Tensor expect = full.get(name).slice(0, begin, count).copy_contiguous();
      CHECK_MESSAGE(shard.get(name).shape() == expect.shape(), name);
      CHECK_MESSAGE(std::memcmp(shard.get(name).data(), expect.data(), expect.nbytes()) == 0, name);
      CHECK(shard.get(name).owns_data());
    };
    const auto same_cols = [&](const std::string& name, std::int64_t begin, std::int64_t count) {
      const Tensor expect = full.get(name).slice(1, begin, count).copy_contiguous();
      CHECK_MESSAGE(shard.get(name).shape() == expect.shape(), name);
      CHECK_MESSAGE(std::memcmp(shard.get(name).data(), expect.data(), expect.nbytes()) == 0, name);
    };
    for (int i = 0; i < 2; ++i) {
      const std::string p = "model.layers." + std::to_string(i) + ".";
      same_rows(p + "self_attn.q_proj.weight", 2 * hd, hd);
      same_rows(p + "self_attn.k_proj.weight", hd, hd);
      same_rows(p + "self_attn.v_proj.weight", hd, hd);
      same_cols(p + "self_attn.o_proj.weight", 2 * hd, hd);
      same_rows(p + "mlp.gate_proj.weight", r.ffn.begin, r.ffn.size());
      same_rows(p + "mlp.up_proj.weight", r.ffn.begin, r.ffn.size());
      same_cols(p + "mlp.down_proj.weight", r.ffn.begin, r.ffn.size());
      // Norms are replicated by handle.
      CHECK(shard.get(p + "input_layernorm.weight").data() ==
            full.get(p + "input_layernorm.weight").data());
    }
    CHECK(shard.get("model.embed_tokens.weight").data() ==
          full.get("model.embed_tokens.weight").data());
    if (!tied) same_rows("lm_head.weight", r.vocab.begin, r.vocab.size());
  }
}

TEST_CASE("shard_weights: converting the shard gives the whole tensor's conversion, sliced") {
  const ModelConfig c = tiny_config();
  const Weights full = tiny_weights(c);
  for (const DType dtype : {DType::BF16, DType::Q8_0}) {
    const Weights whole = converted(full, c, dtype);
    for (int world : {2, 3, 4}) {
      CAPTURE(world);
      for (const RankShard& r : plan_tensor_parallel(c, world)) {
        const Weights shard = converted_shard(full, c, r, dtype);
        const std::string down = "model.layers.1.mlp.down_proj.weight";
        const std::string o = "model.layers.0.self_attn.o_proj.weight";
        // Rows of a converted tensor are contiguous blocks or elements, so
        // the expected bytes are rows of the whole conversion, column-cut.
        for (const std::string& name : {down, o}) {
          const Tensor& got = shard.get(name);
          const Tensor& all = whole.get(name);
          CHECK(got.dtype() == dtype);
          const std::size_t row_bytes = all.nbytes() / static_cast<std::size_t>(all.dim(0));
          const std::size_t got_row = got.nbytes() / static_cast<std::size_t>(got.dim(0));
          const std::int64_t col0 = name == down ? r.ffn.begin : r.q_heads.begin * c.head_dim;
          const std::size_t offset = dtype_nbytes(dtype, col0);
          for (std::int64_t row = 0; row < got.dim(0); ++row) {
            const auto* a = static_cast<const unsigned char*>(all.data()) +
                            static_cast<std::size_t>(row) * row_bytes + offset;
            const auto* b = static_cast<const unsigned char*>(got.data()) +
                            static_cast<std::size_t>(row) * got_row;
            CHECK_MESSAGE(std::memcmp(a, b, got_row) == 0, name << " row " << row);
          }
        }
      }
    }
  }
}

TEST_CASE("shard_weights refuses a projection that is not f32") {
  const ModelConfig c = tiny_config();
  Weights w = tiny_weights(c);
  convert_weights_bf16(w, c);
  try {
    shard_weights(w, c, plan_tensor_parallel(c, 2)[0]);
    FAIL_CHECK("no exception");
  } catch (const std::invalid_argument& e) {
    CHECK(contains(e.what(), "model.layers.0.self_attn.q_proj.weight' is bf16"));
  }
}

TEST_CASE("shard_weights refuses a full tensor that is not the shape the config describes") {
  // A slice of too large a tensor has the shard's shape, so once it is cut
  // nothing can tell that the checkpoint and config.json disagree. The
  // single-process constructor refuses the same pair.
  const auto error_of = [](const Weights& w, const ModelConfig& c, int world) -> std::string {
    for (const RankShard& r : plan_tensor_parallel(c, world)) {
      try {
        shard_weights(w, c, r);
      } catch (const std::runtime_error& e) {
        return e.what();
      }
    }
    return "accepted on every rank";
  };
  const ModelConfig c = tiny_config(/*tied=*/false);
  const Weights full = tiny_weights(c);

  struct Change {
    const char* what;
    std::int64_t ModelConfig::*member;
    std::int64_t value;
    const char* tensor;  ///< the first tensor that contradicts the config
    const char* shapes;
  };
  for (const Change& x : {
           Change{"narrower MLP", &ModelConfig::intermediate_size, 96, "mlp.gate_proj.weight",
                  "f32[128, 64], expected f32[96, 64]"},
           Change{"wider MLP", &ModelConfig::intermediate_size, 160, "mlp.gate_proj.weight",
                  "f32[128, 64], expected f32[160, 64]"},
           Change{"fewer query heads", &ModelConfig::num_attention_heads, 2,
                  "self_attn.q_proj.weight", "f32[128, 64], expected f32[64, 64]"},
           Change{"more query heads", &ModelConfig::num_attention_heads, 8,
                  "self_attn.q_proj.weight", "f32[128, 64], expected f32[256, 64]"},
           Change{"fewer KV heads", &ModelConfig::num_key_value_heads, 1,
                  "self_attn.k_proj.weight", "f32[64, 64], expected f32[32, 64]"},
           Change{"smaller head_dim", &ModelConfig::head_dim, 16, "self_attn.q_proj.weight",
                  "f32[128, 64], expected f32[64, 64]"},
           Change{"smaller vocabulary", &ModelConfig::vocab_size, 30, "lm_head.weight",
                  "f32[40, 64], expected f32[30, 64]"},
           Change{"larger vocabulary", &ModelConfig::vocab_size, 50, "lm_head.weight",
                  "f32[40, 64], expected f32[50, 64]"},
       }) {
    CAPTURE(std::string(x.what));
    ModelConfig other = c;
    other.*x.member = x.value;
    for (const int world : {1, 2}) {
      CAPTURE(world);
      const std::string error = error_of(full, other, world);
      CHECK_MESSAGE(contains(error, x.tensor), error);
      CHECK_MESSAGE(contains(error, x.shapes), error);
    }
  }

  // Every tensor that is cut is checked, in both dimensions.
  for (const char* suffix : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                             "lm_head"}) {
    const std::string name = std::string(suffix) == "lm_head"
                                 ? "lm_head.weight"
                                 : "model.layers.1." + std::string(suffix) + ".weight";
    const std::int64_t rows = full.get(name).dim(0);
    const std::int64_t cols = full.get(name).dim(1);
    for (const Shape& shape : {Shape{rows + 1, cols}, Shape{rows, cols + 1}}) {
      Weights w = full;
      w.replace(name, Tensor::zeros(shape));
      const std::string error = error_of(w, c, 2);
      CHECK_MESSAGE(contains(error, "tensor '" + name + "' is f32" + shape.to_string()), error);
    }
  }
  CHECK(error_of(full, c, 2) == "accepted on every rank");
}

TEST_CASE("tensor parallel, ranks as threads: the tiny model matches the single-process model") {
  for (const bool tied : {true, false}) {
    const ModelConfig c = tiny_config(tied);
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      for (int world = 1; world <= 4; ++world) {
        CAPTURE(tied);
        CAPTURE(world);
        check_tiny(c, world, dtype);
      }
    }
  }
}

TEST_CASE("tensor parallel: a shard planned for another world size is rejected by name") {
  const ModelConfig c = tiny_config();
  const Weights full = tiny_weights(c);
  // Rank 0 of a 2-rank plan holds q heads [0, 2); at 4 ranks it should hold [0, 1).
  const Weights wrong = shard_weights(full, c, plan_tensor_parallel(c, 2)[0]);
  ThreadGroup group(4);
  try {
    Model m(c, wrong, 32, group.comm(0));
    FAIL_CHECK("constructed");
  } catch (const std::runtime_error& e) {
    CHECK(contains(e.what(), "model.layers.0.self_attn.q_proj.weight"));
    CHECK(contains(e.what(), "expected f32[32, 64]"));
  }
}

TEST_CASE("tensor parallel: forward() rejects bad arguments on every rank, before any collective") {
  const ModelConfig c = tiny_config();
  const Weights full = tiny_weights(c);
  const std::vector<RankShard> plan = plan_tensor_parallel(c, 2);
  ThreadGroup group(2);
  std::vector<std::string> errors(2);
  group.run([&](int rank) {
    Model m(c, shard_weights(full, c, plan[static_cast<std::size_t>(rank)]), 16, group.comm(rank));
    const std::int32_t bad = 40;
    try {
      m.forward(std::span(&bad, 1), 0);
    } catch (const std::invalid_argument& e) {
      errors[static_cast<std::size_t>(rank)] = e.what();
    }
    // The group is still usable: both ranks run a pass together.
    const std::int32_t ok = 1;
    m.forward(std::span(&ok, 1), 0);
  });
  for (const std::string& e : errors) CHECK(contains(e, "token id 40 at index 0"));
}

TEST_CASE("ThreadGroup: a rank that throws aborts the others' collectives instead of hanging") {
  ThreadGroup group(3);
  CHECK_THROWS_WITH_AS(group.run([&](int rank) {
                         if (rank == 1) throw std::logic_error("rank 1 failed");
                         float x = 1.0f;
                         group.comm(rank).allreduce_sum(&x, 1);
                       }),
                       "rank 1 failed", std::logic_error);
}

TEST_CASE("ThreadGroup: allgatherv refuses a send buffer inside recv, as MPI does") {
  ThreadGroup group(2);
  CHECK_THROWS_WITH_AS(group.run([&](int rank) {
                         std::vector<float> recv(4, 0.0f);
                         const std::int64_t counts[] = {2, 2}, displs[] = {0, 2};
                         group.comm(rank).allgatherv(recv.data() + 2 * rank, recv.data(), counts,
                                                     displs);
                       }),
                       "ThreadGroup::allgatherv: send overlaps recv", std::logic_error);
}

// ===========================================================================
// Overlapping the allreduces with compute (Model::set_overlap_chunks)
// ===========================================================================

namespace {

constexpr int kOverlapSteps = 6;
/// A prefill of the 7-token prompt, then kOverlapSteps decode steps.
constexpr std::int64_t kOverlapPasses = 1 + kOverlapSteps;

/// Every rank's run of the tiny model at `world` ranks, and the calls each
/// rank's communicator got.
struct GroupRun {
  std::vector<TinyRun> runs;
  std::vector<ThreadGroup::Counts> counts;
};

/// The tiny model at `world` ranks in `dtype` with set_overlap_chunks(k)
/// (k = 1: off), the group's allreduces deferred to wait() if `defer`.
/// `then_k`, if given, is set after k, before the run.
/// `decode_k`, if given, replaces k after the prefill.
GroupRun overlap_run(const ModelConfig& c, const Weights& full, int world, DType dtype, int k,
                     bool defer, std::optional<int> then_k = std::nullopt,
                     std::optional<int> decode_k = std::nullopt) {
  const std::vector<std::int32_t> prompt = {3, 17, 5, 29, 11, 0, 38};
  const std::vector<RankShard> plan = plan_tensor_parallel(c, world);
  ThreadGroup group(world);
  group.defer_allreduces(defer);
  GroupRun out;
  out.runs.resize(static_cast<std::size_t>(world));
  group.run([&](int rank) {
    const auto r = static_cast<std::size_t>(rank);
    Model m(c, converted_shard(full, c, plan[r], dtype), 32, group.comm(rank));
    m.set_overlap_chunks(k);
    if (then_k) m.set_overlap_chunks(*then_k);
    out.runs[r] = tiny_run(m, prompt, kOverlapSteps, [&] {
      if (decode_k) m.set_overlap_chunks(*decode_k);
    });
  });
  for (int rank = 0; rank < world; ++rank) out.counts.push_back(group.counts(rank));
  return out;
}

/// Bit for bit: every step's logits, the ids, the hidden states, the cache.
bool same_bits(const TinyRun& a, const TinyRun& b) {
  if (a.logits != b.logits || a.ids != b.ids || a.hidden_fingerprint != b.hidden_fingerprint) {
    return false;
  }
  if (a.cache_k.size() != b.cache_k.size()) return false;
  for (std::size_t l = 0; l < a.cache_k.size(); ++l) {
    if (a.cache_k[l].shape() != b.cache_k[l].shape() ||
        std::memcmp(a.cache_k[l].data(), b.cache_k[l].data(), a.cache_k[l].nbytes()) != 0) {
      return false;
    }
  }
  return true;
}

}  // namespace

TEST_CASE("overlap, ranks as threads: K in {2, 3, 7} matches the non-overlapped run, every format") {
  // hidden 64 is 8 granules of 8 features and the prompt 7 rows, so every
  // pass cuts exactly K chunks per projection: 64 / 7 and 7 / 2, 7 / 3 are
  // uneven. 2 projections x 2 layers x K chunks per pass.
  const ModelConfig c = tiny_config();
  const Weights full = tiny_weights(c);
  const std::int64_t per_pass = 2 * c.num_hidden_layers;
  int bitwise = 0, compared = 0;
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    for (int world = 1; world <= 4; ++world) {
      const GroupRun off = overlap_run(c, full, world, dtype, 1, false);
      for (int rank = 0; rank < world; ++rank) {
        const ThreadGroup::Counts& n = off.counts[static_cast<std::size_t>(rank)];
        CHECK(n.allreduce == per_pass * kOverlapPasses);
        CHECK(n.started == 0);
        CHECK(n.progress == 0);
      }
      for (const int k : {2, 3, 7}) {
        for (const bool defer : {false, true}) {
          const std::string label = std::string(dtype_name(dtype)) + " world " +
                                    std::to_string(world) + " K " + std::to_string(k) +
                                    (defer ? " deferred" : " synchronous");
          CAPTURE(label);
          const GroupRun on = overlap_run(c, full, world, dtype, k, defer);
          for (int rank = 0; rank < world; ++rank) {
            const auto r = static_cast<std::size_t>(rank);
            const TinyRun& got = on.runs[r];
            const TinyRun& want = off.runs[r];
            REQUIRE(got.logits.size() == want.logits.size());
            for (std::size_t s = 0; s < got.logits.size(); ++s) {
              assert_allclose(got.logits[s], want.logits[s], tol::kMatmul,
                              label + " rank " + std::to_string(rank) + " step " +
                                  std::to_string(s) + (s == 0 ? " (prefill)" : " (decode)"));
            }
            CHECK(got.ids == want.ids);
            for (std::size_t l = 0; l < got.cache_k.size(); ++l) {
              assert_allclose(got.cache_k[l], want.cache_k[l], tol::kMatmul, label + " cached keys");
            }
            // The replicated state stays bit-identical across ranks.
            CHECK(got.hidden_fingerprint == on.runs[0].hidden_fingerprint);
            CHECK(got.logits == on.runs[0].logits);
            ++compared;
            if (same_bits(got, want)) ++bitwise;

            const ThreadGroup::Counts& n = on.counts[r];
            const std::int64_t chunks = per_pass * kOverlapPasses * k;
            CHECK(n.started == chunks);
            CHECK(n.waited == chunks);
            CHECK(n.outstanding == 0);
            CHECK(n.progress == chunks);  // once per chunk, after its matmul
            // Every chunk of a projection is in flight before the first wait,
            // and progress() runs while the earlier chunks are: all but the
            // first chunk's call find a request outstanding.
            CHECK(n.max_outstanding == k);
            CHECK(n.progress_in_flight == per_pass * kOverlapPasses * (k - 1));
            // Deferred, nothing reduces outside wait(); synchronous, each
            // start is the base class's allreduce_sum.
            CHECK(n.allreduce == (defer ? 0 : chunks));
          }
        }
      }
    }
  }
  // The prefill's row chunks change some kernels' tiling, and the decode
  // steps inherit that through the cache, so only some runs keep every bit.
  MESSAGE("overlap vs off: " << bitwise << " of " << compared
                             << " rank runs bit-identical (logits, hidden states, cache)");
}

TEST_CASE("overlap: a decode step's chunks give the very bits of the unchunked pass") {
  // Prefill without overlap, decode with it. A decode step cuts output
  // features, and every kernel computes an output feature the same way
  // whichever features share its call (what makes them thread-count
  // independent), so each element is the same dot product to the bit, and the
  // group sums it in the same rank order. A prefill cuts rows, and a kernel
  // picks its tiling (and so its rounding) by the row count, so a prefill is
  // held to tol::kMatmul only, above.
  const ModelConfig c = tiny_config();
  const Weights full = tiny_weights(c);
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    for (const int world : {1, 2, 4}) {
      const GroupRun off = overlap_run(c, full, world, dtype, 1, true);
      for (const int k : {2, 3, 7}) {
        CAPTURE(dtype_name(dtype));
        CAPTURE(world);
        CAPTURE(k);
        const GroupRun on = overlap_run(c, full, world, dtype, 1, true, std::nullopt, k);
        for (std::size_t r = 0; r < on.runs.size(); ++r) {
          CHECK(on.counts[r].started == 2 * c.num_hidden_layers * kOverlapSteps * k);
          CHECK(same_bits(on.runs[r], off.runs[r]));
        }
      }
    }
  }
}

TEST_CASE("overlap: the deferred and the synchronous communicator give the same bits") {
  // The same chunks summed in the same rank order: only the time of the sum
  // differs, so any difference means the model touched a buffer before its
  // wait().
  const ModelConfig c = tiny_config(false);
  const Weights full = tiny_weights(c);
  for (const int world : {2, 4}) {
    for (const int k : {2, 7}) {
      CAPTURE(world);
      CAPTURE(k);
      const GroupRun sync = overlap_run(c, full, world, DType::Q8_0, k, false);
      const GroupRun deferred = overlap_run(c, full, world, DType::Q8_0, k, true);
      for (std::size_t r = 0; r < sync.runs.size(); ++r) {
        CHECK(same_bits(sync.runs[r], deferred.runs[r]));
      }
    }
  }
}

TEST_CASE("overlap: K past the units cuts one chunk per unit; K <= 1 is the default pass") {
  const ModelConfig c = tiny_config();
  const Weights full = tiny_weights(c);
  const std::int64_t per_pass = 2 * c.num_hidden_layers;
  const GroupRun off = overlap_run(c, full, 2, DType::F32, 1, false);

  // K = 64: the prefill cuts its 7 rows, each decode step its 8 granules.
  const GroupRun many = overlap_run(c, full, 2, DType::F32, 64, true);
  for (std::size_t r = 0; r < 2; ++r) {
    CHECK(many.counts[r].started == per_pass * (7 + 8 * kOverlapSteps));
    CHECK(many.counts[r].progress == many.counts[r].started);
    CHECK(many.counts[r].max_outstanding == 8);
    CHECK(many.counts[r].outstanding == 0);
    CHECK(many.runs[r].ids == off.runs[r].ids);
    for (std::size_t s = 0; s < many.runs[r].logits.size(); ++s) {
      assert_allclose(many.runs[r].logits[s], off.runs[r].logits[s], tol::kMatmul, "K 64");
    }
  }

  // Overlap set, then turned off again (0 and -3 mean off too): the very
  // calls and bits of a model that never had it.
  for (const int k_off : {1, 0, -3}) {
    CAPTURE(k_off);
    const GroupRun back = overlap_run(c, full, 2, DType::F32, 3, true, k_off);
    for (std::size_t r = 0; r < 2; ++r) {
      CHECK(back.counts[r].allreduce == off.counts[r].allreduce);
      CHECK(back.counts[r].started == 0);
      CHECK(back.counts[r].progress == 0);
      CHECK(same_bits(back.runs[r], off.runs[r]));
    }
  }
}

TEST_CASE("overlap: a single-process model stores K and computes exactly as before") {
  const ModelConfig c = tiny_config();
  const Weights full = tiny_weights(c);
  const std::vector<std::int32_t> prompt = {3, 17, 5, 29, 11, 0, 38};
  Model plain(c, full, 32);
  CHECK(plain.overlap_chunks() == 1);
  const TinyRun want = tiny_run(plain, prompt, kOverlapSteps);
  Model m(c, full, 32);
  m.set_overlap_chunks(5);
  CHECK(m.overlap_chunks() == 5);
  CHECK(same_bits(tiny_run(m, prompt, kOverlapSteps), want));
  m.set_overlap_chunks(-2);
  CHECK(m.overlap_chunks() == 1);
}

// ===========================================================================
// SmolLM2-135M against the oracle
// ===========================================================================

namespace {

void check_smollm2(const Format& format, int world) {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE((oracle_workload_files(format)));
  ThreadGroup group(world);
  std::vector<RankResults> results(static_cast<std::size_t>(world));
  group.run([&](int rank) {
    Model m = smollm2_rank(format, group.comm(rank));
    results[static_cast<std::size_t>(rank)] = run_oracle_workload(m, format);
  });
  for (int rank = 0; rank < world; ++rank) {
    const RankResults& r = results[static_cast<std::size_t>(rank)];
    check_rank_results(r, format,
                       "threads world " + std::to_string(world) + " rank " + std::to_string(rank));
    CHECK_MESSAGE(fingerprint(r) == fingerprint(results[0]),
                  "rank " << rank << " disagrees with rank 0 on the replicated state");
  }
}

}  // namespace

TEST_CASE("SmolLM2 tensor parallel (threads), f32 at 2 ranks: the oracle, id for id") {
  check_smollm2(kF32, 2);
}

TEST_CASE("SmolLM2 tensor parallel (threads), f32 at 4 ranks: the oracle, id for id" *
          doctest::skip(kTsan)) {
  check_smollm2(kF32, 4);
}

TEST_CASE("SmolLM2 tensor parallel (threads), q8_0 at 3 ranks: its oracle, id for id" *
          doctest::skip(kTsan)) {
  check_smollm2(kQ8_0, 3);
}
