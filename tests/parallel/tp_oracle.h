// Shared by tests/parallel (ranks as threads) and tests/mpi (ranks as MPI
// processes): SmolLM2-135M and its oracle data, sharded models, and the
// comparisons a tensor-parallel rank is held to.
//
// A tensor-parallel model computes the same matrices as the single-process
// one; only the order of the additions inside o_proj, down_proj and the
// allreduce differs. So it is held to the single-process model's oracle and
// tolerances unchanged (tests/common/tolerances.h), and its greedy ids must
// match torch's id for id.
//
// Header-only, used by one translation unit per test executable.

#ifndef MINILLM_TESTS_PARALLEL_TP_ORACLE_H
#define MINILLM_TESTS_PARALLEL_TP_ORACLE_H

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <system_error>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/tolerances.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/ops.h"
#include "minillm/parallel.h"

// Sanitizers: GCC defines the macros, Clang has the feature tests.
#if defined(__SANITIZE_THREAD__)
#define MINILLM_TP_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define MINILLM_TP_TSAN 1
#endif
#endif
#ifndef MINILLM_TP_TSAN
#define MINILLM_TP_TSAN 0
#endif
#if defined(__SANITIZE_ADDRESS__)
#define MINILLM_TP_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MINILLM_TP_ASAN 1
#endif
#endif
#ifndef MINILLM_TP_ASAN
#define MINILLM_TP_ASAN 0
#endif

namespace minillm::test::tp {

#if defined(NDEBUG) && !MINILLM_TP_TSAN && !MINILLM_TP_ASAN
#define MINILLM_TP_RELEASE 1
#else
#define MINILLM_TP_RELEASE 0
#endif

inline constexpr bool kTsan = MINILLM_TP_TSAN;
inline constexpr bool kSanitized = MINILLM_TP_TSAN || MINILLM_TP_ASAN;
inline constexpr bool kRelease = MINILLM_TP_RELEASE;

inline const char* const kModel = "SmolLM2-135M";
inline constexpr int kPrompts = 3;
inline constexpr std::int64_t kGenerate = 64;
/// Room for the longest prompt (15 tokens) plus the whole greedy generation.
inline constexpr std::int64_t kMaxSeq = 128;

/// Records a skip, naming the files, if the checkpoint is not there.
inline bool skip_without_checkpoint() {
  std::string missing;
  for (const char* name : {"config.json", "model.safetensors"}) {
    const std::filesystem::path file = models_dir() / kModel / name;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec)) {
      if (!missing.empty()) missing += ", ";
      missing += file.string();
    }
  }
  if (missing.empty()) return false;
  const std::string reason =
      "missing model file: " + missing + " — run `python oracle/generate.py` to download it";
  note_skip(reason);
  MESSAGE("SKIP: " << reason);
  return true;
}

inline const ModelConfig& smollm2_config() {
  static const ModelConfig cfg =
      ModelConfig::from_json_file(models_dir() / kModel / "config.json");
  return cfg;
}

/// The F32 checkpoint, loaded once per process.
inline const Weights& smollm2_weights() {
  static const Weights weights = load_checkpoint(models_dir() / kModel);
  return weights;
}

/// One weight format and the oracle section that holds its golden data.
struct Format {
  const char* name;     ///< "f32", "bf16" or "q8_0"
  DType dtype;
  const char* section;  ///< "model" or "model_q8_0" under oracle/data/
};
inline constexpr Format kF32{"f32", DType::F32, "model"};
/// BF16 is held to the fp32 oracle itself: its weights are the F32 ones.
inline constexpr Format kBf16{"bf16", DType::BF16, "model"};
inline constexpr Format kQ8_0{"q8_0", DType::Q8_0, "model_q8_0"};

/// `full` (F32) cut to `shard` and converted to `dtype`, as from_dir does.
inline Weights converted_shard(const Weights& full, const ModelConfig& cfg, const RankShard& shard,
                               DType dtype) {
  Weights w = shard_weights(full, cfg, shard);
  if (dtype == DType::BF16) convert_weights_bf16(w, cfg);
  if (dtype == DType::Q8_0) quantize_weights_q8_0(w, cfg);
  return w;
}

/// `full` (F32) converted to `dtype` whole, for a single-process model.
inline Weights converted(const Weights& full, const ModelConfig& cfg, DType dtype) {
  Weights w = full;
  if (dtype == DType::BF16) convert_weights_bf16(w, cfg);
  if (dtype == DType::Q8_0) quantize_weights_q8_0(w, cfg);
  return w;
}

/// This rank's SmolLM2 model in `format`, built from the shared checkpoint.
inline Model smollm2_rank(const Format& format, Communicator& comm,
                          std::int64_t max_seq_len = kMaxSeq) {
  const ModelConfig& cfg = smollm2_config();
  const RankShard shard =
      plan_tensor_parallel(cfg, comm.size())[static_cast<std::size_t>(comm.rank())];
  return Model(cfg, converted_shard(smollm2_weights(), cfg, shard, format.dtype), max_seq_len,
               comm);
}

inline std::string prompt_file(int p, const std::string& what, const std::string& section) {
  return section + "/p" + std::to_string(p) + "_" + what + ".npy";
}

inline std::vector<std::string> prompt_files(int p, const std::string& section) {
  std::vector<std::string> files = {prompt_file(p, "input_ids", section),
                                    prompt_file(p, "logits", section),
                                    prompt_file(p, "greedy_ids", section)};
  for (std::int64_t j = 0; j <= smollm2_config().num_hidden_layers; ++j) {
    files.push_back(prompt_file(p, "hidden_" + std::to_string(j), section));
  }
  return files;
}

inline std::vector<std::int32_t> prompt_ids(int p, const std::string& section) {
  return oracle_npy(prompt_file(p, "input_ids", section)).as_i32_narrowing();
}

/// Under a sanitizer only p2, the longest prompt, and 16 greedy tokens, as
/// tests/model does under TSan: TSan runs the forward pass ~40x slower than
/// release, and ASan on a 4-vCPU CI runner, with up to 4 rank threads, took
/// 250 s for the full workload. The release build (the mpi CI job runs this
/// test from it) checks every prompt and all 64 tokens.
inline std::vector<int> prompts_to_check() {
  if (kSanitized) return {2};
  return {0, 1, 2};
}
inline std::int64_t greedy_tokens_to_check() { return kSanitized ? 16 : kGenerate; }

/// What one prefill shows: every hidden state the hook sees, and the logits.
struct Pass {
  std::vector<Tensor> hidden;  ///< num_hidden_layers + 1 states, [n, hidden]
  std::vector<float> logits;   ///< [vocab]
};

inline Pass record_prefill(Model& model, std::span<const std::int32_t> ids) {
  Pass pass;
  model.reset();
  model.set_hidden_state_hook(
      [&](std::int64_t, const Tensor& hidden) { pass.hidden.push_back(hidden.copy_contiguous()); });
  const std::span<const float> logits = model.forward(ids, 0);
  pass.logits.assign(logits.begin(), logits.end());
  model.set_hidden_state_hook({});
  return pass;
}

/// ops::argmax, torch.argmax's tie and NaN rules, on a logit row.
inline std::int32_t argmax_of(std::span<const float> logits) {
  const Tensor row = Tensor::wrap(const_cast<float*>(logits.data()),
                                  Shape{static_cast<std::int64_t>(logits.size())});
  return ops::argmax(row);
}

/// Greedy generation of n_tokens ids after prefilling `ids` from position 0.
inline std::vector<std::int32_t> greedy(Model& model, std::span<const std::int32_t> ids,
                                        std::int64_t n_tokens) {
  model.reset();
  std::span<const float> logits = model.forward(ids, 0);
  std::vector<std::int32_t> got;
  for (std::int64_t i = 0; i < n_tokens; ++i) {
    const std::int32_t next = argmax_of(logits);
    got.push_back(next);
    if (i + 1 < n_tokens) logits = model.forward(std::span(&next, 1), model.kv_cache().seq_len());
  }
  return got;
}

/// FNV-1a over every byte a pass produced: ranks that agree bit for bit
/// agree on this.
inline std::uint64_t fingerprint(const Pass& pass) {
  std::uint64_t h = 1469598103934665603ull;
  const auto mix = [&](const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  };
  for (const Tensor& t : pass.hidden) mix(t.data(), t.nbytes());
  mix(pass.logits.data(), pass.logits.size() * sizeof(float));
  return h;
}

inline std::span<const float> span_of(const Tensor& t) {
  return {t.f32(), static_cast<std::size_t>(t.numel())};
}

/// The share of `tol` that the worst element uses: max |a - e| / (atol + rtol |e|).
/// Above 1 means the comparison fails.
inline double tolerance_use(std::span<const float> actual, std::span<const float> expected,
                            Tolerance tol) {
  double worst = 0.0;
  for (std::size_t i = 0; i < actual.size() && i < expected.size(); ++i) {
    const double e = expected[i];
    const double bound = tol.atol + tol.rtol * std::fabs(e);
    worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - e) / bound);
  }
  return worst;
}

/// `pass` (prompt p in `format`) against the oracle: every hidden state in
/// layer order, stopping at the first that drifts past kHiddenState, then
/// the last row's logits against kLogits. Reports the worst errors.
inline void check_pass_against_oracle(const Pass& pass, int p, const Format& format,
                                      const std::string& label) {
  const std::int64_t n_layers = smollm2_config().num_hidden_layers;
  const std::int64_t vocab = smollm2_config().vocab_size;
  REQUIRE(pass.hidden.size() == static_cast<std::size_t>(n_layers + 1));
  double max_use = 0.0;
  std::int64_t use_at = 0;
  for (std::int64_t j = 0; j <= n_layers; ++j) {
    const Tensor& actual = pass.hidden[static_cast<std::size_t>(j)];
    const Tensor expected =
        oracle_npy(prompt_file(p, "hidden_" + std::to_string(j), format.section)).to_tensor();
    const CloseResult r = compare(actual, expected, tol::kHiddenState);
    const double use = tolerance_use(span_of(actual), span_of(expected), tol::kHiddenState);
    if (use > max_use) {
      max_use = use;
      use_at = j;
    }
    if (!r.ok) {
      assert_allclose(actual, expected, tol::kHiddenState,
                      label + ": hidden state " + std::to_string(j) +
                          " is the first that drifts past tol::kHiddenState");
      break;
    }
  }
  const std::vector<float> all = oracle_npy(prompt_file(p, "logits", format.section)).as_f32();
  const auto n = static_cast<std::int64_t>(pass.hidden.front().dim(0));
  REQUIRE(all.size() == static_cast<std::size_t>(n * vocab));
  const std::span<const float> last(all.data() + (n - 1) * vocab, static_cast<std::size_t>(vocab));
  const CloseResult lr = compare(pass.logits, last, tol::kLogits);
  assert_allclose(pass.logits, last, tol::kLogits, label + ": last-row logits");
  MESSAGE(label << ": worst hidden state uses " << 100.0 * max_use << "% of kHiddenState (state "
                << use_at << "); logits max abs " << lr.max_abs_error << ", "
                << 100.0 * tolerance_use(pass.logits, last, tol::kLogits) << "% of kLogits");
}

/// The first n greedy oracle ids of prompt p in `format`.
inline std::vector<std::int32_t> oracle_greedy(int p, const Format& format, std::int64_t n) {
  std::vector<std::int32_t> ids =
      oracle_npy(prompt_file(p, "greedy_ids", format.section)).as_i32_narrowing();
  REQUIRE(static_cast<std::int64_t>(ids.size()) == kGenerate);
  ids.resize(static_cast<std::size_t>(n));
  return ids;
}

/// Every oracle file run_oracle_workload reads for `format`; skip on these
/// before building any model, so that every rank skips alike.
inline std::vector<std::string> oracle_workload_files(const Format& format) {
  std::vector<std::string> files = {"attention/input_ids.npy"};
  for (const int layer : {0, 15}) {
    files.push_back("attention/l" + std::to_string(layer) + "_k_rope.npy");
    files.push_back("attention/l" + std::to_string(layer) + "_v_proj.npy");
  }
  for (const int p : prompts_to_check()) {
    for (const std::string& f : prompt_files(p, format.section)) files.push_back(f);
  }
  return files;
}

/// What one rank produces for the oracle checks. Collective: every rank of
/// the model's group runs it at once.
struct RankResults {
  std::vector<Pass> prefills;                     ///< one per prompts_to_check()
  std::vector<std::vector<std::int32_t>> greedy;  ///< one per prompts_to_check()
  /// The attention oracle's prompt, prefilled: this rank's cached keys and
  /// values for layers 0 and 15, [n, local kv heads, head_dim].
  std::vector<Tensor> cache_k, cache_v;
  ShardRange kv_heads;
};

inline RankResults run_oracle_workload(Model& model, const Format& format) {
  RankResults out;
  for (const int p : prompts_to_check()) {
    const std::vector<std::int32_t> ids = prompt_ids(p, format.section);
    out.prefills.push_back(record_prefill(model, ids));
    out.greedy.push_back(greedy(model, ids, greedy_tokens_to_check()));
  }
  const std::vector<std::int32_t> ids = oracle_npy("attention/input_ids.npy").as_i32_narrowing();
  const auto n = static_cast<std::int64_t>(ids.size());
  model.reset();
  model.forward(ids, 0);
  for (const int layer : {0, 15}) {
    out.cache_k.push_back(model.kv_cache().k(layer, n).copy_contiguous());
    out.cache_v.push_back(model.kv_cache().v(layer, n).copy_contiguous());
  }
  out.kv_heads = model.shard().kv_heads;
  return out;
}

/// One rank's results against the oracle: hidden states and logits, greedy
/// ids id for id, and the KV cache against torch's keys and values for this
/// rank's KV heads (the fp32 oracle's, so only for an F32 or BF16 model).
inline void check_rank_results(const RankResults& r, const Format& format, const std::string& label) {
  const std::vector<int> prompts = prompts_to_check();
  REQUIRE(r.prefills.size() == prompts.size());
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    const int p = prompts[i];
    const std::string where = label + " " + format.name + " p" + std::to_string(p);
    check_pass_against_oracle(r.prefills[i], p, format, where);
    assert_equal(r.greedy[i], oracle_greedy(p, format, greedy_tokens_to_check()),
                 where + " greedy ids");
  }
  if (format.dtype == DType::Q8_0) return;  // attention/ holds the fp32 model's
  const std::int64_t hd = smollm2_config().head_dim;
  const std::int64_t kv = smollm2_config().num_key_value_heads;
  for (std::size_t li = 0; li < 2; ++li) {
    const int layer = li == 0 ? 0 : 15;
    const std::string tag = "attention/l" + std::to_string(layer);
    // The oracle's [n, kv_heads, head_dim], cut to this rank's heads.
    const auto slice_heads = [&](const std::vector<float>& all) {
      const auto n = static_cast<std::int64_t>(all.size()) / (kv * hd);
      std::vector<float> out;
      for (std::int64_t t = 0; t < n; ++t) {
        const float* row = all.data() + (t * kv + r.kv_heads.begin) * hd;
        out.insert(out.end(), row, row + r.kv_heads.size() * hd);
      }
      return out;
    };
    const Tolerance tol = layer == 0 ? tol::kProjection : tol::kHiddenState;
    assert_allclose(span_of(r.cache_k[li]), slice_heads(oracle_npy(tag + "_k_rope.npy").as_f32()),
                    tol, label + " layer " + std::to_string(layer) + " cached keys");
    assert_allclose(span_of(r.cache_v[li]), slice_heads(oracle_npy(tag + "_v_proj.npy").as_f32()),
                    tol, label + " layer " + std::to_string(layer) + " cached values");
  }
}

/// FNV-1a of everything a rank's results replicate: the hidden states, the
/// logits and the greedy ids, which every rank must agree on bit for bit.
inline std::uint64_t fingerprint(const RankResults& r) {
  std::uint64_t h = 0;
  for (const Pass& p : r.prefills) h = h * 31 + fingerprint(p);
  for (const auto& ids : r.greedy) {
    for (const std::int32_t id : ids) h = h * 1099511628211ull + static_cast<std::uint32_t>(id);
  }
  return h;
}

/// KL(p || q) in nats between the distributions two logit rows stand for,
/// in double (as tests/model's Q8_0 gate computes it).
inline double kl_divergence(std::span<const float> p_logits, std::span<const float> q_logits) {
  const auto log_sum_exp = [](std::span<const float> l) {
    const double m = *std::max_element(l.begin(), l.end());
    double sum = 0.0;
    for (const float x : l) sum += std::exp(static_cast<double>(x) - m);
    return m + std::log(sum);
  };
  const double lp = log_sum_exp(p_logits);
  const double lq = log_sum_exp(q_logits);
  double kl = 0.0;
  for (std::size_t i = 0; i < p_logits.size(); ++i) {
    const double log_p = p_logits[i] - lp;
    kl += std::exp(log_p) * (log_p - (q_logits[i] - lq));
  }
  return kl;
}

// ---- pipeline parallelism (docs/pipeline.md) -------------------------------

/// This rank's SmolLM2 model in a TP x PP grid: its stage of `pp`, cut to its
/// shard of `tp` (nullptr: no tensor parallelism), as from_dir does.
inline Model smollm2_grid_rank(const Format& format, Communicator* tp, Communicator& pp,
                               std::int64_t max_seq_len = kMaxSeq) {
  const ModelConfig& cfg = smollm2_config();
  const ShardRange layers = plan_pipeline(cfg, pp.size())[static_cast<std::size_t>(pp.rank())];
  Weights w = stage_weights(smollm2_weights(), cfg, layers, pp.rank(), pp.size());
  if (tp != nullptr) {
    w = shard_weights(w, cfg,
                      plan_tensor_parallel(cfg, tp->size())[static_cast<std::size_t>(tp->rank())]);
  }
  if (format.dtype == DType::BF16) convert_weights_bf16(w, cfg);
  if (format.dtype == DType::Q8_0) quantize_weights_q8_0(w, cfg);
  return Model(cfg, std::move(w), max_seq_len, ParallelGroups{tp, &pp});
}

/// What one pipeline stage sees of a prefill: the hidden states its hook
/// fires for (its layers' inputs, and the final norm's output on the last
/// stage), by index, and the logits every stage returns.
struct StagePass {
  std::map<std::int64_t, Tensor> hidden;
  std::vector<float> logits;
};

inline StagePass record_stage_prefill(Model& model, std::span<const std::int32_t> ids) {
  StagePass pass;
  model.reset();
  model.set_hidden_state_hook([&](std::int64_t i, const Tensor& hidden) {
    pass.hidden.emplace(i, hidden.copy_contiguous());
  });
  const std::span<const float> logits = model.forward(ids, 0);
  pass.logits.assign(logits.begin(), logits.end());
  model.set_hidden_state_hook({});
  return pass;
}

/// A stage's hidden states (whichever it has) and the logits against the
/// oracle, at the single-process tolerances.
inline void check_stage_pass_against_oracle(const StagePass& pass, int p, const Format& format,
                                            const std::string& label) {
  for (const auto& [j, actual] : pass.hidden) {
    const Tensor expected =
        oracle_npy(prompt_file(p, "hidden_" + std::to_string(j), format.section)).to_tensor();
    assert_allclose(actual, expected, tol::kHiddenState,
                    label + ": hidden state " + std::to_string(j));
  }
  const std::int64_t vocab = smollm2_config().vocab_size;
  const std::vector<float> all = oracle_npy(prompt_file(p, "logits", format.section)).as_f32();
  const auto n = static_cast<std::int64_t>(all.size()) / vocab;
  const std::span<const float> last(all.data() + (n - 1) * vocab, static_cast<std::size_t>(vocab));
  assert_allclose(pass.logits, last, tol::kLogits, label + ": last-row logits");
}

struct StageResults {
  std::vector<StagePass> prefills;                ///< one per prompts_to_check()
  std::vector<std::vector<std::int32_t>> greedy;  ///< one per prompts_to_check()
};

/// Collective over the whole grid, like run_oracle_workload.
inline StageResults run_stage_workload(Model& model, const Format& format) {
  StageResults out;
  for (const int p : prompts_to_check()) {
    const std::vector<std::int32_t> ids = prompt_ids(p, format.section);
    out.prefills.push_back(record_stage_prefill(model, ids));
    out.greedy.push_back(greedy(model, ids, greedy_tokens_to_check()));
  }
  return out;
}

inline void check_stage_results(const StageResults& r, const Format& format,
                                const std::string& label) {
  const std::vector<int> prompts = prompts_to_check();
  REQUIRE(r.prefills.size() == prompts.size());
  for (std::size_t i = 0; i < prompts.size(); ++i) {
    const int p = prompts[i];
    const std::string where = label + " " + format.name + " p" + std::to_string(p);
    check_stage_pass_against_oracle(r.prefills[i], p, format, where);
    assert_equal(r.greedy[i], oracle_greedy(p, format, greedy_tokens_to_check()),
                 where + " greedy ids");
  }
}

/// FNV-1a over a stage's hidden states (with their indices) and logits.
inline std::uint64_t fingerprint(const StagePass& pass) {
  std::uint64_t h = 1469598103934665603ull;
  const auto mix = [&](const void* data, std::size_t bytes) {
    const auto* q = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) h = (h ^ q[i]) * 1099511628211ull;
  };
  for (const auto& [j, t] : pass.hidden) {
    mix(&j, sizeof(j));
    mix(t.data(), t.nbytes());
  }
  mix(pass.logits.data(), pass.logits.size() * sizeof(float));
  return h;
}

}  // namespace minillm::test::tp

#endif  // MINILLM_TESTS_PARALLEL_TP_ORACLE_H
