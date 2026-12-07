// Speculative decoding — the rejection rule, the drafters and the decoder.
//
// What this suite proves (design/spec-decoding-and-paged-kv.md §4.1):
//
//   * Sampler::distribution is what sample() draws from: sample()'s
//     frequencies pass a chi-square test against it for every stage
//     combination. (The exact parts — one-hot rows, the support, the
//     probabilities against a double-precision reference, the draws pinned
//     to mt19937_64 — are in tests/sampling.)
//   * verify_draft_token returns a token distributed as p for any q: the
//     marginal min(p, q) + (1 - sum min(p, q)) * residual equals p, with the
//     residual the function itself writes, and fixed-seed draws pass a
//     chi-square test against p and accept at the rate 1 - TV(p, q), for q
//     close to, far from and disjoint from p, and for one-hot q.
//   * NgramDraft proposes the documented continuation, longest n and most
//     recent occurrence first.
//   * DraftModel keeps its cache in step with rewinds, and reports the
//     distributions it drew from.
//   * Greedy: the decoder's ids equal plain greedy decoding's, id for id, for
//     every drafter and k, including a drafter that is always right and one
//     that is always wrong, and with a repetition penalty: on the tiny model,
//     and on SmolLM2 against plain greedy and the oracle's greedy ids, with a
//     Q8_0 draft and NgramDraft.
//   * Sampling: on a tiny model with an 8-token vocabulary, the exact
//     distribution of 3-token continuations (4-token at k = 3, so that a
//     step tests a third draft), enumerated, against tens of thousands of
//     fixed-seed speculative runs (chi-square), with draft models that
//     disagree with the target, n-gram drafts, every filter and a repetition
//     penalty, and with the draft and the decoder made from the same params,
//     as the CLI makes them; and the first draft's acceptance rate against
//     1 - TV(p, q).
//   * Stopping (eos inside an accepted run, max_tokens), the stats, the
//     target's cache between steps, and every argument and drafter-contract
//     check.
//   * Adversarial drafters, greedy: always right or wrong, wrong at every
//     depth in turn, random, silent, eos-only and eos inside a right draft,
//     at k from 1 to 31, with eos absent, never produced, first, sixth or
//     last, in a target cache with room to spare and in one of exactly
//     prompt + max_tokens positions: plain generation's ids and eos flag.
//   * The greedy loop on paged sequences (forks of one prompt, taking turns
//     step by step, rollback by truncate, with and without prefix caching):
//     the cache's invariants after every step, the parent untouched, each
//     fork's verification rows bit for bit the own cache's, one copy on
//     write per fork, and prefix-cache newcomers that read exactly their
//     tokens' keys and values, never a cached block of rejected drafts.
//   * p == q: a drafter whose q is the target's p bit for bit is never
//     rejected, every filter and the penalty included; verify_draft_token
//     accepts p == q with one uniform per test, and when p and q differ only
//     by a rounding at d it accepts at p(d) / q(d) and falls back to p.
//   * The fast paths (the fused sampler calls the decoder and DraftModel
//     make, verify_draft_token's one-pass residual) move no draw: verdicts,
//     residuals, proposals and generated ids equal, from the same seeds,
//     those of a copy of the code before them (common/legacy_sampler.h).
//
// Every statistical check is Pearson's chi-square (or a binomial bound) at a
// false-failure probability of 1e-6 for a correct implementation, with fixed
// seeds: each check is deterministic, and passes or fails the same way on
// every run on a given platform. The 1e-6 is what a different libm's last
// ulp of exp, which can move single draws, would have to beat. Each check
// also shows it has power: the same counts fail against the wrong
// distribution (q instead of p).
//
// The SmolLM2 cases run on two kernel threads. The decoder's ids cannot
// depend on the thread count (every threaded op is bitwise thread-invariant,
// tests/common/thread_invariant.h), and two keep the suite light on a shared
// machine. Release and debug builds run the whole matrix: three oracle
// prompts, k in {1, 2, 4, 8}, 32 tokens, 9 s in release. ASan runs that
// about 5 times slower (46 s, 21 s for the slowest case) and TSan slower
// still, so under either they run one prompt per drafter, k in {1, 4} and 16
// tokens (see kSanitized): what a sanitizer can find in the decoder (its
// buffers, the cache rewinds) every step exercises, and test_model already
// runs the model's kernels under both.
//
// TSan skips the sampling cases on the tiny model (kTsan): tens of thousands
// of generations on a model so small that every kernel call runs inline on
// the calling thread, so there is no race in them to find, and they are most
// of TSan's time: on an M-series Mac, 240 s of the 268 that the cases needing
// no checkpoint take (macOS CI's TSan run of the whole suite took 287 s).
// Under ASan the Linux runner takes 4 times as long as a Mac over the cases
// that need no checkpoint (156 s against 37); at that ratio TSan would run
// past ctest's 600 s limit. ASan, debug and release builds run them.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/allclose.h"
#include "common/legacy_sampler.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/tiny_model.h"
#include "common/tolerances.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/paged_kv_cache.h"
#include "minillm/runtime.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"

// Sanitizers: GCC defines the macros, Clang has the feature tests.
#if defined(__SANITIZE_THREAD__)
#define MINILLM_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define MINILLM_TEST_TSAN 1
#endif
#endif
#ifndef MINILLM_TEST_TSAN
#define MINILLM_TEST_TSAN 0
#endif
#if defined(__SANITIZE_ADDRESS__)
#define MINILLM_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define MINILLM_TEST_ASAN 1
#endif
#endif
#ifndef MINILLM_TEST_ASAN
#define MINILLM_TEST_ASAN 0
#endif

using namespace minillm;
using namespace minillm::test;
namespace fs = std::filesystem;

namespace {

/// Under a sanitizer the SmolLM2 cases run a smaller matrix; see the file
/// comment.
constexpr bool kSanitized = MINILLM_TEST_TSAN || MINILLM_TEST_ASAN;

/// TSan skips the sampling cases on the tiny model; see the file comment.
constexpr bool kTsan = MINILLM_TEST_TSAN;

template <class E, class F>
std::string thrown(F&& f) {
  try {
    f();
  } catch (const E& e) {
    return e.what();
  } catch (const std::exception& e) {
    FAIL_CHECK("threw the wrong exception type: " << e.what());
    return {};
  }
  FAIL_CHECK("returned without throwing");
  return {};
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

// ---------------------------------------------------------------------------
// Chi-square goodness of fit
// ---------------------------------------------------------------------------

/// z with P(N(0, 1) > z) = 1e-6.
constexpr double kZ = 4.753424;

/// The chi-square value with df degrees of freedom that a correct
/// implementation exceeds with probability 1e-6 (Wilson-Hilferty). It
/// overestimates for df < 3 (27.5 against the exact 23.9 at df = 1), which
/// errs towards fewer false failures, never more.
double chi_square_critical(std::int64_t df) {
  const double d = static_cast<double>(df);
  const double a = 2.0 / (9.0 * d);
  return d * std::pow(1.0 - a + kZ * std::sqrt(a), 3.0);
}

struct Fit {
  double statistic = 0.0;
  std::int64_t df = 0;
  double critical = std::numeric_limits<double>::infinity();
  std::int64_t draws = 0;
  std::int64_t impossible = 0;  ///< draws of an outcome of probability 0
  double tv = 0.0;              ///< total variation, empirical against expected

  bool ok() const { return impossible == 0 && statistic < critical; }
};

/// Pearson's chi-square of `counts` (draws per outcome) against `probs`
/// (normalized here, in double). Outcomes expected fewer than 5 times are
/// pooled into one cell so that the chi-square approximation holds;
/// outcomes of probability 0 are left out, and any draw of one is counted in
/// `impossible`.
Fit fit(std::span<const std::int64_t> counts, std::span<const double> probs) {
  REQUIRE(counts.size() == probs.size());
  Fit f;
  f.draws = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
  const double total_p = std::accumulate(probs.begin(), probs.end(), 0.0);
  REQUIRE(total_p > 0.0);
  const auto n = static_cast<double>(f.draws);

  std::vector<std::pair<double, double>> cells;  // (expected, observed)
  double pooled_expected = 0.0;
  double pooled_observed = 0.0;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    const double p = probs[i] / total_p;
    const auto observed = static_cast<double>(counts[i]);
    f.tv += 0.5 * std::abs(observed / n - p);
    if (p == 0.0) {
      f.impossible += counts[i];
      continue;
    }
    if (n * p < 5.0) {
      pooled_expected += n * p;
      pooled_observed += observed;
    } else {
      cells.emplace_back(n * p, observed);
    }
  }
  if (pooled_expected >= 5.0 || (cells.empty() && pooled_expected > 0.0)) {
    cells.emplace_back(pooled_expected, pooled_observed);
  } else if (pooled_expected > 0.0) {
    // Too little to stand alone: folded into the smallest cell.
    auto smallest = std::min_element(cells.begin(), cells.end());
    smallest->first += pooled_expected;
    smallest->second += pooled_observed;
  }
  for (const auto& [expected, observed] : cells) {
    f.statistic += (observed - expected) * (observed - expected) / expected;
  }
  f.df = static_cast<std::int64_t>(cells.size()) - 1;
  if (f.df > 0) f.critical = chi_square_critical(f.df);
  return f;
}

std::string describe(const Fit& f) {
  return "chi2 " + std::to_string(f.statistic) + " (df " + std::to_string(f.df) +
         ", critical " + std::to_string(f.critical) + "), TV " + std::to_string(f.tv) + ", " +
         std::to_string(f.impossible) + " impossible draws of " + std::to_string(f.draws);
}

/// The counts fit `probs`.
void check_fits(std::span<const std::int64_t> counts, std::span<const double> probs,
                const std::string& label) {
  const Fit f = fit(counts, probs);
  CHECK_MESSAGE(f.ok(), label << ": " << describe(f));
}

/// The counts do not fit `probs`: the check above has the power to tell.
void check_rejects(std::span<const std::int64_t> counts, std::span<const double> probs,
                   const std::string& label) {
  const Fit f = fit(counts, probs);
  CHECK_MESSAGE(!f.ok(), label << " should not fit: " << describe(f));
}

/// `successes` of `trials` is within kZ standard deviations of rate p (both
/// tails, so at most 2e-6 false failures); exact when p is 0 or 1.
void check_rate(std::int64_t successes, std::int64_t trials, double p, const std::string& label) {
  const double n = static_cast<double>(trials);
  const double mean = n * p;
  const double sd = std::sqrt(n * p * (1.0 - p));
  CHECK_MESSAGE(std::abs(static_cast<double>(successes) - mean) <= kZ * sd + 1e-9,
                label << ": " << successes << " of " << trials << ", expected " << mean
                      << " +- " << kZ * sd);
}

std::vector<double> as_double(std::span<const float> v) { return {v.begin(), v.end()}; }

/// sum min(p, q) = 1 - TV(p, q): the probability that a draft d ~ q is accepted.
double overlap(std::span<const float> p, std::span<const float> q) {
  double s = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    s += std::min(static_cast<double>(p[i]), static_cast<double>(q[i]));
  }
  return s;
}

/// A random distribution over `n` ids: softmax of N(0, scale^2) logits.
std::vector<float> random_distribution(std::int64_t n, std::uint64_t seed, float scale = 1.0f) {
  const Tensor t = random_tensor({n}, seed);
  std::vector<float> probs(static_cast<std::size_t>(n));
  double total = 0.0;
  for (std::int64_t i = 0; i < n; ++i) total += std::exp(scale * t.f32()[i]);
  for (std::int64_t i = 0; i < n; ++i) {
    probs[static_cast<std::size_t>(i)] =
        static_cast<float>(std::exp(scale * t.f32()[i]) / total);
  }
  return probs;
}

/// `probs` with every id outside `keep` zeroed, renormalized.
std::vector<float> restricted(std::vector<float> probs, const std::set<std::int32_t>& keep) {
  double total = 0.0;
  for (std::size_t i = 0; i < probs.size(); ++i) {
    if (keep.count(static_cast<std::int32_t>(i)) == 0) probs[i] = 0.0f;
    total += probs[i];
  }
  for (float& v : probs) v = static_cast<float>(v / total);
  return probs;
}

/// SplitMix64's output for state `seed`: what DraftModel seeds its RNG with
/// (speculative.h).
constexpr std::uint64_t splitmix64(std::uint64_t seed) {
  std::uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
static_assert(splitmix64(0) == 0xe220a8397b1dcdafULL, "SplitMix64's first output for seed 0");

SamplingParams sampling(float temperature, std::int64_t top_k = 0, float top_p = 1.0f,
                        float penalty = 1.0f, std::uint64_t seed = 42) {
  SamplingParams p;
  p.temperature = temperature;
  p.top_k = top_k;
  p.top_p = top_p;
  p.repetition_penalty = penalty;
  p.seed = seed;
  return p;
}

/// See spread_weights().
constexpr float kEmbedScale = 0.25f;

/// random_weights with the embedding, and so the tied LM head, scaled down.
/// At full scale a random tiny model's logits are dominated by the input
/// token's dot product with its own embedding, which puts nearly all the mass
/// on repeating the last token: 3-token continuations would have a
/// perplexity of 1 to 3, and a chi-square over them almost nothing to test.
/// At 1/4 scale their perplexity is 41 to 258 of 512 in the sampling cases
/// below, and greedy continuations change token every few steps instead of
/// settling into one repeated token.
Weights spread_weights(const ModelConfig& cfg, std::uint64_t seed) {
  Weights w = random_weights(cfg, seed);
  Tensor embedding = w.get("model.embed_tokens.weight");  // shares the storage
  for (std::int64_t i = 0; i < embedding.numel(); ++i) embedding.f32()[i] *= kEmbedScale;
  return w;
}

// ---------------------------------------------------------------------------
// Drafters made for the tests
// ---------------------------------------------------------------------------

/// Knows the answer: `script` is the prompt plus the target's greedy
/// continuation. Always right proposes what the script says follows the
/// context, so every draft is accepted; always wrong proposes the id after
/// it, so the first draft of every step is rejected.
class ScriptedDraft : public DraftSource {
 public:
  enum class Mode { kRight, kWrong };

  ScriptedDraft(std::vector<std::int32_t> script, std::int64_t vocab, Mode mode)
      : script_(std::move(script)), vocab_(vocab), mode_(mode) {}

  std::int64_t vocab_size() const override { return vocab_; }

  void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
               DraftProposal& out) override {
    REQUIRE(context.size() <= script_.size());
    CHECK(std::equal(context.begin(), context.end(), script_.begin()));
    out.tokens.clear();
    out.probs.clear();
    out.forward_passes = 0;
    for (std::size_t pos = context.size();
         pos < script_.size() && static_cast<std::int64_t>(out.tokens.size()) < max_tokens; ++pos) {
      const std::int32_t right = script_[pos];
      out.tokens.push_back(mode_ == Mode::kRight
                               ? right
                               : static_cast<std::int32_t>((right + 1) % vocab_));
    }
  }

  void reset() override {}

 private:
  std::vector<std::int32_t> script_;
  std::int64_t vocab_;
  Mode mode_;
};

/// Wraps a drafter and checks, at every proposal, the decoder's state
/// between steps: the target's cache holds every context token but the
/// last. Counts the proposals, the max_tokens asked for, and violations.
class CacheChecker : public DraftSource {
 public:
  CacheChecker(DraftSource& inner, const Model& target) : inner_(inner), target_(target) {}

  std::int64_t vocab_size() const override { return inner_.vocab_size(); }

  void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
               DraftProposal& out) override {
    ++calls;
    asked.push_back(max_tokens);
    if (target_.kv_cache().seq_len() != static_cast<std::int64_t>(context.size()) - 1) {
      ++violations;
    }
    inner_.propose(context, max_tokens, out);
  }

  void reset() override { inner_.reset(); }

  std::int64_t calls = 0;
  std::int64_t violations = 0;
  std::vector<std::int64_t> asked;

 private:
  DraftSource& inner_;
  const Model& target_;
};

/// A drafter that breaks DraftSource's contract as told.
class BrokenDraft : public DraftSource {
 public:
  BrokenDraft(std::int64_t vocab, std::function<void(DraftProposal&)> make)
      : vocab_(vocab), make_(std::move(make)) {}

  std::int64_t vocab_size() const override { return vocab_; }
  void propose(std::span<const std::int32_t>, std::int64_t, DraftProposal& out) override {
    out = DraftProposal{};
    make_(out);
  }
  void reset() override {}

 private:
  std::int64_t vocab_;
  std::function<void(DraftProposal&)> make_;
};

// ---------------------------------------------------------------------------
// Plain decoding, the reference
// ---------------------------------------------------------------------------

/// Plain greedy decoding as src/cli/generate.h runs it: a prefill of the whole
/// prompt, then one token per forward(), each id sample()'s argmax with the
/// prompt and the ids so far as the history. `params` must be greedy; its
/// repetition penalty applies.
std::vector<std::int32_t> plain_greedy(Model& model, std::span<const std::int32_t> prompt,
                                       std::int64_t n_tokens,
                                       const SamplingParams& params = {}) {
  REQUIRE(params.temperature <= 0.0f);
  Sampler greedy(params);
  model.reset();
  std::span<const float> logits = model.forward(prompt, 0);
  std::vector<std::int32_t> history(prompt.begin(), prompt.end());
  std::vector<std::int32_t> ids;
  std::vector<float> scratch;
  for (std::int64_t i = 0; i < n_tokens; ++i) {
    scratch.assign(logits.begin(), logits.end());
    const std::int32_t next = greedy.sample(scratch, history);
    ids.push_back(next);
    history.push_back(next);
    if (i + 1 < n_tokens) logits = model.forward(std::span(&next, 1), model.kv_cache().seq_len());
  }
  return ids;
}

/// Whether the history a row is chosen with decides ids of `ids`, the
/// plain_greedy continuation of `prompt` under `params`: some id changes
/// with the id before it left out of its history, as a row verified with its
/// step's starting context has it, and some id changes with itself put in,
/// as a row verified with every draft of its step has it.
bool history_decides(Model& model, std::span<const std::int32_t> prompt,
                     std::span<const std::int32_t> ids, const SamplingParams& params) {
  Sampler greedy(params);
  model.reset();
  std::span<const float> logits = model.forward(prompt, 0);
  std::vector<std::int32_t> history(prompt.begin(), prompt.end());
  std::vector<float> scratch;
  const auto choose = [&](std::span<const std::int32_t> h) {
    scratch.assign(logits.begin(), logits.end());
    return greedy.sample(scratch, h);
  };
  bool without_previous = false;
  bool with_itself = false;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    REQUIRE(choose(history) == ids[i]);
    if (i > 0 && choose(std::span(history).first(history.size() - 1)) != ids[i]) {
      without_previous = true;
    }
    history.push_back(ids[i]);
    if (choose(history) != ids[i]) with_itself = true;
    if (i + 1 < ids.size()) logits = model.forward(ids.subspan(i, 1), model.kv_cache().seq_len());
  }
  return without_previous && with_itself;
}

/// The exact joint distribution of the first `depth` ids plain sampling
/// draws after `prompt`, as [vocab^depth] with x_1 most significant: each
/// factor is Sampler::distribution of a one-shot pass over the prompt and
/// the ids before it, with that history, as plain generation sees them.
std::vector<double> sequence_distribution(Model& model, const SamplingParams& params,
                                          std::span<const std::int32_t> prompt, int depth) {
  const std::int64_t vocab = model.config().vocab_size;
  const Sampler sampler(params);
  std::vector<double> joint(static_cast<std::size_t>(std::pow(vocab, depth)), 0.0);
  std::vector<float> probs(static_cast<std::size_t>(vocab));
  std::vector<std::int32_t> context(prompt.begin(), prompt.end());

  const std::function<void(int, std::size_t, double)> walk = [&](int level, std::size_t index,
                                                                 double mass) {
    if (level == depth) {
      joint[index] = mass;
      return;
    }
    model.reset();
    sampler.distribution(model.forward(context, 0), context, probs);
    const std::vector<float> here = probs;
    for (std::int64_t x = 0; x < vocab; ++x) {
      const double px = here[static_cast<std::size_t>(x)];
      if (px == 0.0) continue;
      context.push_back(static_cast<std::int32_t>(x));
      walk(level + 1, index * static_cast<std::size_t>(vocab) + static_cast<std::size_t>(x),
           mass * px);
      context.pop_back();
    }
  };
  walk(0, 0, 1.0);
  return joint;
}

std::size_t sequence_index(std::span<const std::int32_t> ids, std::int64_t vocab) {
  std::size_t index = 0;
  for (const std::int32_t id : ids) {
    index = index * static_cast<std::size_t>(vocab) + static_cast<std::size_t>(id);
  }
  return index;
}

/// The counters agree with each other and with what was generated.
void check_stats_consistent(const SpeculativeStats& st, std::int64_t prefills,
                            std::int64_t generated) {
  CHECK(st.generated == generated);
  CHECK(st.target_passes == st.steps + prefills);
  CHECK(st.accepted <= st.proposed);
  std::int64_t steps = 0;
  std::int64_t accepted = 0;
  for (std::size_t j = 0; j < st.accepted_per_step.size(); ++j) {
    steps += st.accepted_per_step[j];
    accepted += static_cast<std::int64_t>(j) * st.accepted_per_step[j];
  }
  CHECK(steps == st.steps);
  CHECK(accepted == st.accepted);
  CHECK(std::accumulate(st.accepted_at.begin(), st.accepted_at.end(), std::int64_t{0}) ==
        st.accepted);
  for (std::size_t i = 0; i < st.tested_at.size(); ++i) {
    CHECK(st.accepted_at[i] <= st.tested_at[i]);
    // Depth i + 1 is tested only after depth i was accepted.
    if (i + 1 < st.tested_at.size()) CHECK(st.tested_at[i + 1] <= st.accepted_at[i]);
  }
}

}  // namespace

// ===========================================================================
// Params and construction
// ===========================================================================

TEST_CASE("SpeculativeParams: 1 <= num_draft <= kMaxForwardAllTokens - 1") {
  SpeculativeParams p;
  CHECK_NOTHROW(p.validate());
  CHECK(p.to_string() == "num_draft=4");
  p.num_draft = 0;
  CHECK_THROWS_AS(p.validate(), std::invalid_argument);
  p.num_draft = Model::kMaxForwardAllTokens - 1;
  CHECK_NOTHROW(p.validate());
  p.num_draft = Model::kMaxForwardAllTokens;
  CHECK_THROWS_AS(p.validate(), std::invalid_argument);
}

TEST_CASE("NgramDraft needs 1 <= min_ngram <= max_ngram, and fits any vocabulary") {
  CHECK_NOTHROW(NgramDraft(3, 1));
  CHECK_NOTHROW(NgramDraft(2, 2));
  CHECK_THROWS_AS(NgramDraft(2, 0), std::invalid_argument);
  CHECK_THROWS_AS(NgramDraft(1, 2), std::invalid_argument);
  CHECK(NgramDraft().vocab_size() == 0);
  CHECK(NgramDraft().max_ngram() == 3);
  CHECK(NgramDraft().min_ngram() == 1);
}

TEST_CASE("SpeculativeDecoder rejects a drafter with another vocabulary, and bad params") {
  const ModelConfig cfg = tiny_config();
  Model target(cfg, random_weights(cfg, 1), 16);
  ModelConfig other = cfg;
  other.vocab_size = 41;
  Model wrong(other, random_weights(other, 2), 16);
  Model right(cfg, random_weights(cfg, 3), 16);

  DraftModel wrong_draft(wrong, SamplingParams{});
  CHECK(contains(thrown<std::invalid_argument>(
                     [&] { SpeculativeDecoder(target, wrong_draft, SamplingParams{}); }),
                 "41"));
  DraftModel right_draft(right, SamplingParams{});
  CHECK_NOTHROW(SpeculativeDecoder(target, right_draft, SamplingParams{}));
  NgramDraft ngram;
  CHECK_THROWS_AS(SpeculativeDecoder(target, ngram, SamplingParams{}, SpeculativeParams{0}),
                  std::invalid_argument);
  CHECK_THROWS_AS(SpeculativeDecoder(target, ngram, sampling(1.0f, -1)), std::invalid_argument);
  CHECK_THROWS_AS(DraftModel(right, sampling(1.0f, 0, 0.0f)), std::invalid_argument);

  const SpeculativeDecoder decoder(target, ngram, SamplingParams{}, SpeculativeParams{6});
  CHECK(decoder.stats().accepted_per_step.size() == 7);
  CHECK(decoder.stats().tested_at.size() == 6);
  CHECK(decoder.stats().accepted_at.size() == 6);
  CHECK(decoder.stats().acceptance_rate() == 0.0);
  CHECK(decoder.stats().tokens_per_step() == 0.0);
  CHECK(decoder.params().num_draft == 6);
  CHECK(decoder.sampling().temperature == 0.0f);
}

// ===========================================================================
// The rejection rule
// ===========================================================================

namespace {

struct RuleCase {
  const char* name;
  std::vector<float> p;
  std::vector<float> q;  ///< empty: one-hot at `fixed`
  std::int32_t fixed = -1;
};

std::vector<RuleCase> rule_cases() {
  constexpr std::int64_t kV = 10;
  std::vector<RuleCase> cases;
  const std::vector<float> p = random_distribution(kV, 1, 1.5f);
  // Close: p times a near-flat distribution, i.e. a little noise on p's logits.
  std::vector<float> close = p;
  {
    const std::vector<float> noise = random_distribution(kV, 2, 0.3f);
    double total = 0.0;
    for (std::size_t i = 0; i < close.size(); ++i) total += close[i] * noise[i];
    for (std::size_t i = 0; i < close.size(); ++i) {
      close[i] = static_cast<float>(close[i] * noise[i] / total);
    }
  }
  cases.push_back({"q close to p", p, close});
  cases.push_back({"q far from p", p, random_distribution(kV, 3, 2.0f)});
  // p as top-k / top-p leave it, with q's mass partly outside its support.
  const std::vector<float> top = restricted(p, {0, 2, 3, 7});
  cases.push_back({"q with support outside p's", top, random_distribution(kV, 4, 1.0f)});
  cases.push_back({"q disjoint from p", top, restricted(random_distribution(kV, 5), {1, 5, 8})});
  cases.push_back({"q equal to p", p, p});
  // One-hot drafts: a likely token, an unlikely one, and one p rules out.
  std::int32_t likely = 0;
  for (std::int32_t i = 1; i < kV; ++i) {
    if (p[static_cast<std::size_t>(i)] > p[static_cast<std::size_t>(likely)]) likely = i;
  }
  cases.push_back({"one-hot q at p's mode", p, {}, likely});
  const auto unlikely = static_cast<std::int32_t>((likely + 1) % kV);
  cases.push_back({"one-hot q at an unlikely token", p, {}, unlikely});
  cases.push_back({"one-hot q outside p's support", top, {}, 1});
  return cases;
}

std::vector<float> one_hot(std::size_t n, std::int32_t at) {
  std::vector<float> v(n, 0.0f);
  v[static_cast<std::size_t>(at)] = 1.0f;
  return v;
}

}  // namespace

TEST_CASE("verify_draft_token: the marginal min(p, q) + P(reject) * residual is p") {
  // Arithmetic, no sampling: with the residual the function itself writes on
  // a rejection, P(emit x) = q(x) min(1, p(x) / q(x)) + P(reject) r(x),
  // which must be p(x) up to float rounding (tol::kReduction).
  for (const RuleCase& c : rule_cases()) {
    CAPTURE(c.name);
    const std::size_t n = c.p.size();
    const std::vector<float> q = c.q.empty() ? one_hot(n, c.fixed) : c.q;

    // A draft d with p(d) >= q(d) is always accepted. Without any other,
    // as for q = p, nothing is ever rejected.
    std::vector<std::int32_t> rejectable;
    for (std::int32_t d = 0; d < static_cast<std::int32_t>(n); ++d) {
      const auto at = static_cast<std::size_t>(d);
      if (q[at] > 0.0f && c.p[at] < q[at]) rejectable.push_back(d);
    }
    std::vector<float> residual(n, -1.0f);
    Sampler sampler(sampling(1.0f));
    if (rejectable.empty()) {
      for (std::int32_t d = 0; d < static_cast<std::int32_t>(n); ++d) {
        if (q[static_cast<std::size_t>(d)] > 0.0f) {
          CHECK(verify_draft_token(c.p, c.q, d, sampler, residual).accepted);
        }
      }
      continue;
    }
    // Make the function reject once, to read the residual it draws from.
    bool rejected = false;
    for (int attempt = 0; attempt < 1000 && !rejected; ++attempt) {
      for (const std::int32_t d : rejectable) {
        rejected = rejected || !verify_draft_token(c.p, c.q, d, sampler, residual).accepted;
      }
    }
    REQUIRE(rejected);
    const double accept = overlap(c.p, q);
    double residual_mass = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      CHECK(residual[i] == std::max(c.p[i] - q[i], 0.0f));
      residual_mass += residual[i];
    }
    std::vector<float> marginal(n);
    for (std::size_t i = 0; i < n; ++i) {
      marginal[i] = static_cast<float>(std::min(c.p[i], q[i]) +
                                       (1.0 - accept) * residual[i] / residual_mass);
    }
    assert_allclose(marginal, c.p, tol::kReduction, std::string(c.name) + ": the marginal");
  }
}

TEST_CASE("verify_draft_token: fixed-seed draws are distributed as p, accepted at 1 - TV(p, q)") {
  constexpr std::int64_t kDraws = 200000;
  for (const RuleCase& c : rule_cases()) {
    const std::string label = c.name;
    const std::size_t n = c.p.size();
    const std::vector<float> q = c.q.empty() ? one_hot(n, c.fixed) : c.q;
    Sampler draft(sampling(1.0f, 0, 1.0f, 1.0f, 7));     // draws d ~ q
    Sampler decoder(sampling(1.0f, 0, 1.0f, 1.0f, 11));  // the rule's RNG
    std::vector<float> residual(n);
    std::vector<std::int64_t> emitted(n, 0);
    std::vector<std::int64_t> drafts(n, 0);
    std::int64_t accepted = 0;
    std::int64_t wrong_token = 0;
    for (std::int64_t i = 0; i < kDraws; ++i) {
      const std::int32_t d = c.q.empty() ? c.fixed : draft.sample_from(c.q);
      ++drafts[static_cast<std::size_t>(d)];
      const TokenVerdict v = verify_draft_token(c.p, c.q, d, decoder, residual);
      if (v.accepted) {
        ++accepted;
        if (v.token != d) ++wrong_token;
      }
      ++emitted[static_cast<std::size_t>(v.token)];
    }
    CHECK_MESSAGE(wrong_token == 0, label << ": an accepted verdict must carry the draft token");
    check_fits(emitted, as_double(c.p), label + ": emitted tokens against p");
    check_rate(accepted, kDraws, overlap(c.p, q), label + ": acceptance against 1 - TV(p, q)");
    // Power: the drafts are distributed as q, so unless q is p they do not
    // fit p — a rule that accepted everything would fail above.
    if (overlap(c.p, q) < 0.99) check_rejects(drafts, as_double(c.p), label + ": the drafts");
  }
}

TEST_CASE("verify_draft_token: with no residual mass the replacement is drawn from p") {
  // Two distributions cannot have p <= q everywhere and p(d) < q(d) except
  // through rounding; an unnormalized p reproduces that case on a large
  // scale. d = 1 is accepted half the time; on rejection max(p - q, 0) is 0
  // everywhere, and the replacement comes from p: 0 twice as often as 1.
  const std::vector<float> p{0.5f, 0.25f};
  const std::vector<float> q{0.5f, 0.5f};
  Sampler decoder(sampling(1.0f, 0, 1.0f, 1.0f, 3));
  std::vector<float> residual(2);
  std::vector<std::int64_t> replacements(2, 0);
  std::int64_t accepted = 0;
  constexpr std::int64_t kTrials = 40000;
  for (std::int64_t i = 0; i < kTrials; ++i) {
    const TokenVerdict v = verify_draft_token(p, q, 1, decoder, residual);
    if (v.accepted) {
      ++accepted;
    } else {
      ++replacements[static_cast<std::size_t>(v.token)];
    }
  }
  check_rate(accepted, kTrials, 0.5, "acceptance of d = 1");
  check_fits(replacements, std::vector<double>{2.0 / 3.0, 1.0 / 3.0}, "replacements against p");
}

TEST_CASE("verify_draft_token checks its arguments before drawing") {
  const std::vector<float> p{0.25f, 0.75f};
  const std::vector<float> q{0.5f, 0.5f};
  const std::vector<float> empty;
  const std::vector<float> zero_at_1{1.0f, 0.0f};
  const std::vector<float> nan_at_1{0.5f, std::numeric_limits<float>::quiet_NaN()};
  std::vector<float> residual(2);
  std::vector<float> short_residual(1);
  Sampler sampler(sampling(1.0f, 0, 1.0f, 1.0f, 5));
  const auto rejects = [&](std::span<const float> pp, std::span<const float> qq, std::int32_t d,
                           std::span<float> r, const char* what) {
    CHECK(contains(thrown<std::invalid_argument>(
                       [&] { verify_draft_token(pp, qq, d, sampler, r); }),
                   what));
  };
  rejects(empty, empty, 0, residual, "p is empty");
  rejects(p, std::vector<float>{1.0f}, 0, residual, "q has 1 entries");
  rejects(p, q, 0, short_residual, "residual has 1 entries");
  rejects(p, q, 2, residual, "outside [0, 2)");
  rejects(p, q, -1, residual, "outside [0, 2)");
  rejects(p, zero_at_1, 1, residual, "q(1)");
  rejects(p, nan_at_1, 1, residual, "q(1)");
  // Nothing drew: the next uniform is the engine's first output.
  Sampler fresh(sampling(1.0f, 0, 1.0f, 1.0f, 5));
  CHECK(sampler.uniform() == fresh.uniform());
  // p(d) >= q(d) always passes; one-hot q accepts d at rate p(d).
  for (int i = 0; i < 100; ++i) CHECK(verify_draft_token(p, q, 1, sampler, residual).accepted);
}

// ===========================================================================
// Sampler::distribution against sample()'s draws
// ===========================================================================

TEST_CASE("sample() draws from distribution(), for every stage combination") {
  // 144 fits of 10000 draws each over a 24-token row, with and without
  // ties: temperature x top-k x top-p x repetition penalty.
  constexpr std::int64_t kDraws = 10000;
  constexpr std::int64_t kV = 24;
  const std::vector<std::int32_t> history{0, 3, 5, 3, 11};
  const Tensor t = random_tensor({kV}, 90);
  std::vector<float> row(t.f32(), t.f32() + kV);
  for (float& v : row) v *= 2.0f;
  std::vector<float> tied = row;
  for (float& v : tied) v = std::round(v);

  std::uint64_t seed = 100;
  for (const std::vector<float>& logits : {row, tied}) {
    for (const float temperature : {0.6f, 1.0f, 1.7f}) {
      for (const std::int64_t top_k : {0, 1, 4, 9}) {
        for (const float top_p : {1.0f, 0.95f, 0.6f}) {
          for (const float penalty : {1.0f, 1.4f}) {
            const SamplingParams params = sampling(temperature, top_k, top_p, penalty, ++seed);
            Sampler sampler(params);
            std::vector<float> probs(static_cast<std::size_t>(kV));
            sampler.distribution(logits, history, probs);
            std::vector<std::int64_t> counts(static_cast<std::size_t>(kV), 0);
            std::vector<float> scratch;
            for (std::int64_t i = 0; i < kDraws; ++i) {
              scratch = logits;
              ++counts[static_cast<std::size_t>(sampler.sample(scratch, history))];
            }
            check_fits(counts, as_double(probs), params.to_string());
          }
        }
      }
    }
  }

  // Power: the draws at one temperature do not fit the distribution at
  // another, nor the unfiltered one after top-p.
  const auto counts_for = [&](const SamplingParams& params) {
    Sampler sampler(params);
    std::vector<std::int64_t> counts(static_cast<std::size_t>(kV), 0);
    for (std::int64_t i = 0; i < kDraws; ++i) {
      std::vector<float> scratch = row;
      ++counts[static_cast<std::size_t>(sampler.sample(scratch, {}))];
    }
    return counts;
  };
  const auto probs_for = [&](const SamplingParams& params) {
    std::vector<float> probs(static_cast<std::size_t>(kV));
    Sampler(params).distribution(row, {}, probs);
    return as_double(probs);
  };
  check_rejects(counts_for(sampling(1.0f)), probs_for(sampling(1.2f)), "T = 1 against T = 1.2");
  check_rejects(counts_for(sampling(1.0f)), probs_for(sampling(1.0f, 0, 0.9f)),
                "unfiltered against top-p 0.9");
}

// ===========================================================================
// NgramDraft
// ===========================================================================

TEST_CASE("NgramDraft proposes what followed the most recent match of the longest suffix") {
  const auto propose = [](NgramDraft& ngram, std::vector<std::int32_t> context, std::int64_t k) {
    DraftProposal out;
    out.tokens = {99, 98};  // overwritten
    out.probs = {0.5f};
    out.forward_passes = 7;
    ngram.propose(context, k, out);
    CHECK(out.probs.empty());
    CHECK(out.forward_passes == 0);
    return out.tokens;
  };
  using Ids = std::vector<std::int32_t>;
  NgramDraft ngram(3, 1);

  // The 3-gram [1 2 3] occurs at 1; the 2-gram [2 3] more recently, at 6.
  // Longest first: what followed [1 2 3].
  CHECK(propose(ngram, {5, 1, 2, 3, 8, 9, 2, 3, 7, 1, 2, 3}, 4) == Ids{8, 9, 2, 3});
  // [4 7] at 0 and at 3: the most recent wins, and the proposal stops at
  // the end of the context.
  NgramDraft bigram(2, 1);
  CHECK(propose(bigram, {4, 7, 1, 4, 7, 2, 4, 7}, 2) == Ids{2, 4});
  CHECK(propose(bigram, {4, 7, 1, 4, 7, 2, 4, 7}, 5) == Ids{2, 4, 7});
  // No 3- or 2-gram match: the 1-gram [3] at 2.
  CHECK(propose(ngram, {1, 2, 3, 9, 3}, 1) == Ids{9});
  CHECK(propose(ngram, {1, 2, 3, 9, 3}, 8) == Ids{9, 3});
  // An occurrence may overlap the suffix: a run of one token continues.
  CHECK(propose(ngram, {5, 5, 5}, 4) == Ids{5});
  CHECK(propose(ngram, {6, 5, 5, 5, 5}, 4) == Ids{5});
  // Nothing to propose: no match, a context of one token, or matches only
  // shorter than min_ngram.
  CHECK(propose(ngram, {1, 2, 3}, 4).empty());
  CHECK(propose(ngram, {7}, 4).empty());
  NgramDraft at_least_two(3, 2);
  CHECK(propose(at_least_two, {5, 1, 6, 1}, 4).empty());
  CHECK(propose(at_least_two, {5, 1, 6, 5, 1}, 4) == Ids{6, 5, 1});
  // max_ngram longer than the context: n stays below the context's size.
  NgramDraft long_ngram(10, 1);
  CHECK(propose(long_ngram, {2, 2}, 3) == Ids{2});

  // reset() forgets nothing that matters: proposals depend on the context.
  ngram.reset();
  CHECK(propose(ngram, {5, 1, 2, 3, 8, 9, 2, 3, 7, 1, 2, 3}, 4) == Ids{8, 9, 2, 3});

  DraftProposal out;
  CHECK_THROWS_AS(ngram.propose({}, 4, out), std::invalid_argument);
  const Ids one{1};
  CHECK_THROWS_AS(ngram.propose(one, 0, out), std::invalid_argument);
}

// ===========================================================================
// DraftModel
// ===========================================================================

namespace {

/// Records the number of tokens of every pass a model runs.
struct PassRecorder {
  std::vector<std::int64_t> sizes;
  Model::HiddenStateHook hook() {
    return [this](std::int64_t index, const Tensor& hidden) {
      if (index == 0) sizes.push_back(hidden.shape()[0]);
    };
  }
};

}  // namespace

TEST_CASE("DraftModel: greedy proposals are the draft's greedy tokens, across rewinds") {
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 50);
  Model model(cfg, w, 64);
  Model reference(cfg, w, 64);
  PassRecorder passes;
  model.set_hidden_state_hook(passes.hook());
  DraftModel draft(model, SamplingParams{});
  CHECK(draft.vocab_size() == 40);

  const std::vector<std::int32_t> prompt = random_ids(6, 40, 51);
  DraftProposal out;
  const auto check_proposal = [&](const std::vector<std::int32_t>& context, std::int64_t k,
                                  std::vector<std::int64_t> fed, const std::string& label) {
    CAPTURE(label);
    passes.sizes.clear();
    draft.propose(context, k, out);
    CHECK(out.tokens == plain_greedy(reference, context, k));
    CHECK(out.probs.empty());
    CHECK(out.forward_passes == k);
    // The first pass feeds only what the cache does not already hold; then
    // one token per draft but the last.
    fed.resize(static_cast<std::size_t>(k), 1);
    CHECK(passes.sizes == fed);
    CHECK(model.kv_cache().seq_len() == static_cast<std::int64_t>(context.size()) + k - 1);
  };

  check_proposal(prompt, 4, {6}, "the first call prefills the prompt");
  const std::vector<std::int32_t> d = out.tokens;
  // Two drafts accepted, the third replaced by another id.
  std::vector<std::int32_t> step2 = prompt;
  step2.insert(step2.end(), d.begin(), d.begin() + 2);
  step2.push_back((d[2] + 1) % 40);
  check_proposal(step2, 4, {1}, "a rejection at depth 3");
  // Every draft accepted, plus a bonus: d_4 was never fed, so two tokens.
  std::vector<std::int32_t> step3 = step2;
  step3.insert(step3.end(), out.tokens.begin(), out.tokens.end());
  step3.push_back(17);
  check_proposal(step3, 3, {2}, "every draft accepted");
  // A rewind into the prompt, and an unrelated context.
  check_proposal(std::vector<std::int32_t>(prompt.begin(), prompt.begin() + 3), 5, {1},
                 "a rewind into the prompt");
  check_proposal(random_ids(9, 40, 52), 2, {9}, "an unrelated context");
  // The same context again: only its last token is fed.
  check_proposal(random_ids(9, 40, 52), 2, {1}, "the same context again");
  // reset() forgets the cache.
  draft.reset();
  CHECK(model.kv_cache().seq_len() == 0);
  check_proposal(prompt, 4, {6}, "after reset()");
}

TEST_CASE("DraftModel: each probs row is distribution() of the draft's logits, and d_i its draw") {
  const ModelConfig cfg = tiny_config();
  const Weights w = spread_weights(cfg, 53);
  const SamplingParams params = sampling(1.2f, 10, 0.95f, 1.2f, 54);
  Model model(cfg, w, 32);
  DraftModel draft(model, params);
  const std::vector<std::int32_t> context = random_ids(5, 40, 55);
  DraftProposal out;
  draft.propose(context, 3, out);
  REQUIRE(out.tokens.size() == 3);
  REQUIRE(out.probs.size() == 3 * 40);
  CHECK(out.forward_passes == 3);

  // The same passes on another copy, and the same draws on a sampler seeded
  // as the draft's RNG is, with splitmix64(seed): equal to the bit.
  Model reference(cfg, w, 32);
  SamplingParams draft_seeded = params;
  draft_seeded.seed = splitmix64(params.seed);
  Sampler sampler(draft_seeded);
  std::vector<std::int32_t> history = context;
  std::span<const float> logits = reference.forward(context, 0);
  std::vector<float> q(40);
  for (std::size_t i = 0; i < 3; ++i) {
    sampler.distribution(logits, history, q);
    CHECK(std::equal(q.begin(), q.end(), out.probs.begin() + static_cast<std::ptrdiff_t>(i * 40)));
    const std::int32_t d = sampler.sample_from(q);
    CHECK(out.tokens[i] == d);
    history.push_back(d);
    if (i < 2) logits = reference.forward(std::span(&d, 1), static_cast<std::int64_t>(4 + i + 1));
  }

  // reset() re-seeds: the same proposal again.
  draft.reset();
  DraftProposal again;
  draft.propose(context, 3, again);
  CHECK(again.tokens == out.tokens);
  CHECK(again.probs == out.probs);
}

TEST_CASE("DraftModel: proposes fewer at the end of its cache, and checks the context") {
  const ModelConfig cfg = tiny_config();
  Model model(cfg, random_weights(cfg, 56), 8);
  DraftModel draft(model, SamplingParams{});
  DraftProposal out;
  // d_1 .. d_{k-1} must fit after the context; d_k is never fed.
  draft.propose(random_ids(6, 40, 1), 5, out);
  CHECK(out.tokens.size() == 3);
  draft.propose(random_ids(8, 40, 2), 5, out);
  CHECK(out.tokens.size() == 1);
  CHECK(contains(thrown<std::invalid_argument>(
                     [&] { draft.propose(random_ids(9, 40, 3), 5, out); }),
                 "does not fit"));
  std::vector<std::int32_t> bad = random_ids(4, 40, 4);
  bad[2] = 40;
  CHECK(contains(thrown<std::invalid_argument>([&] { draft.propose(bad, 2, out); }),
                 "context id 40 at index 2"));
  bad[2] = -1;
  CHECK_THROWS_AS(draft.propose(bad, 2, out), std::invalid_argument);
  CHECK_THROWS_AS(draft.propose({}, 2, out), std::invalid_argument);
  CHECK_THROWS_AS(draft.propose(random_ids(4, 40, 5), 0, out), std::invalid_argument);
}

// ===========================================================================
// The decoder on the tiny model
// ===========================================================================

TEST_CASE("greedy on the tiny model: the decoder's ids are plain greedy's, every drafter and k") {
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 60);
  Model target(cfg, w, 64);
  Model reference(cfg, w, 64);
  Model same(cfg, w, 64);                         // agrees with the target
  Model other(cfg, spread_weights(cfg, 61), 64);  // mostly does not
  constexpr std::int64_t kTokens = 40;

  std::vector<std::vector<std::int32_t>> prompts = {random_ids(5, 40, 62), random_ids(9, 40, 63),
                                                    random_ids(1, 40, 64)};
  prompts.push_back({1, 2, 3, 4, 1, 2, 3, 4, 1, 2});  // something for NgramDraft to copy

  for (const std::vector<std::int32_t>& prompt : prompts) {
    const std::vector<std::int32_t> expected = plain_greedy(reference, prompt, kTokens);
    std::vector<std::int32_t> script = prompt;
    script.insert(script.end(), expected.begin(), expected.end());
    const std::int64_t prefills = prompt.size() > 1 ? 1 : 0;

    for (const std::int64_t k : {1, 2, 3, 4, 8, 31}) {
      DraftModel agreeing(same, SamplingParams{});
      DraftModel disagreeing(other, SamplingParams{});
      NgramDraft ngram;
      ScriptedDraft right(script, 40, ScriptedDraft::Mode::kRight);
      ScriptedDraft wrong(script, 40, ScriptedDraft::Mode::kWrong);
      const std::pair<const char*, DraftSource*> drafters[] = {
          {"draft model, same weights", &agreeing},
          {"draft model, other weights", &disagreeing},
          {"n-gram", &ngram},
          {"always right", &right},
          {"always wrong", &wrong}};
      for (const auto& [name, drafter] : drafters) {
        const std::string label = std::string(name) + ", k = " + std::to_string(k) +
                                  ", prompt of " + std::to_string(prompt.size());
        CAPTURE(label);
        CacheChecker checker(*drafter, target);
        SpeculativeDecoder decoder(target, checker, SamplingParams{}, SpeculativeParams{k});
        std::vector<std::int32_t> streamed;
        const SpeculativeGeneration gen =
            decoder.generate(prompt, kTokens, -1, [&](std::int32_t id) { streamed.push_back(id); });
        assert_equal(gen.ids, expected, label);
        CHECK(streamed == gen.ids);
        CHECK_FALSE(gen.stopped_at_eos);
        CHECK(checker.violations == 0);

        // Never more drafts than k, nor than the step can use.
        const SpeculativeStats& st = decoder.stats();
        for (const std::int64_t asked : checker.asked) {
          CHECK(asked >= 1);
          CHECK(asked <= k);
        }
        check_stats_consistent(st, prefills, kTokens);
        if (drafter == &right) {
          // Every draft accepted, every step k + 1 tokens until the last.
          CHECK(st.accepted == st.proposed);
          CHECK(st.steps == (kTokens + k) / (k + 1));
        }
        if (drafter == &wrong) {
          // Every first draft rejected: one token per step, as plain decoding.
          CHECK(st.accepted == 0);
          CHECK(st.steps == kTokens);
          CHECK(st.tested_at[0] == kTokens - 1);
          CHECK(st.tokens_per_step() == 1.0);
        }
        if (drafter == &agreeing) CHECK(st.acceptance_rate() > 0.99);
        if (drafter == &ngram) CHECK(st.draft_passes == 0);
      }
    }
  }
}

TEST_CASE("greedy with a repetition penalty: each row's history holds the drafts before it") {
  // The penalty makes each row's argmax depend on the history it is chosen
  // with: the context plus exactly the drafts accepted before that row.
  // Verifying with the step's starting context, or with every draft of the
  // step, changes ids here.
  //
  // Whether it does depends on the prompt, so the prompts are searched for:
  // the first of 5 ids from seed 62 on, and of 9 from seed 63 on, in steps of
  // 2, for which unpenalized greedy goes elsewhere and the history decides
  // ids (history_decides). Fixed seeds would hold on one standard library
  // only: the weights and prompts come from std:: distributions, which libc++
  // and libstdc++ draw differently from the same engine. Seeds 62 and 63 are
  // the ones found on libc++; on libstdc++, penalty 1.3 changes no id there.
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 60);
  Model target(cfg, w, 64);
  Model reference(cfg, w, 64);
  Model same(cfg, w, 64);
  Model other(cfg, spread_weights(cfg, 61), 64);
  constexpr std::int64_t kTokens = 40;
  // Prompt lengths, and the seeds the search starts from.
  constexpr std::pair<std::size_t, std::uint64_t> kPrompts[] = {{5, 62}, {9, 63}};

  // The first seed of `first`, `first + 2`, ... whose prompt of `length` ids
  // the penalty in `params` matters for, as above.
  const auto prompt_seed = [&](std::size_t length, std::uint64_t first,
                               const SamplingParams& params) {
    for (std::uint64_t seed = first; seed < first + 64; seed += 2) {
      const std::vector<std::int32_t> prompt = random_ids(length, 40, seed);
      const std::vector<std::int32_t> ids = plain_greedy(reference, prompt, kTokens, params);
      if (ids != plain_greedy(reference, prompt, kTokens) &&
          history_decides(reference, prompt, ids, params)) {
        return seed;
      }
    }
    FAIL("no prompt of " << length << " ids from seed " << first << " on that penalty "
                         << params.repetition_penalty << " matters for");
    return first;
  };

  for (const float penalty : {1.3f, 2.0f}) {
    SamplingParams params;
    params.repetition_penalty = penalty;
    for (const auto& [length, first] : kPrompts) {
      const std::uint64_t seed = prompt_seed(length, first, params);
      const std::vector<std::int32_t> prompt = random_ids(length, 40, seed);
      const std::vector<std::int32_t> expected = plain_greedy(reference, prompt, kTokens, params);
      std::vector<std::int32_t> script = prompt;
      script.insert(script.end(), expected.begin(), expected.end());
      for (const std::int64_t k : {1, 2, 4, 8}) {
        DraftModel agreeing(same, params);
        DraftModel disagreeing(other, params);
        NgramDraft ngram;
        ScriptedDraft right(script, 40, ScriptedDraft::Mode::kRight);
        ScriptedDraft wrong(script, 40, ScriptedDraft::Mode::kWrong);
        const std::pair<const char*, DraftSource*> drafters[] = {
            {"draft model, same weights", &agreeing},
            {"draft model, other weights", &disagreeing},
            {"n-gram", &ngram},
            {"always right", &right},
            {"always wrong", &wrong}};
        for (const auto& [name, drafter] : drafters) {
          const std::string label = std::string(name) + ", penalty " + std::to_string(penalty) +
                                    ", k = " + std::to_string(k) + ", prompt of " +
                                    std::to_string(prompt.size()) + " (seed " +
                                    std::to_string(seed) + ")";
          CAPTURE(label);
          SpeculativeDecoder decoder(target, *drafter, params, SpeculativeParams{k});
          assert_equal(decoder.generate(prompt, kTokens, -1).ids, expected, label);
          if (drafter == &right) CHECK(decoder.stats().accepted == decoder.stats().proposed);
          if (drafter == &agreeing) CHECK(decoder.stats().acceptance_rate() > 0.99);
        }
      }
    }
  }
}

TEST_CASE("the decoder stops at eos inside an accepted run, and after exactly max_tokens") {
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 65);
  Model target(cfg, w, 64);
  Model reference(cfg, w, 64);
  Model same(cfg, w, 64);
  const std::vector<std::int32_t> prompt = random_ids(4, 40, 66);
  const std::vector<std::int32_t> expected = plain_greedy(reference, prompt, 30);
  std::vector<std::int32_t> script = prompt;
  script.insert(script.end(), expected.begin(), expected.end());

  // eos is the 7th greedy id: generation ends just before its first
  // occurrence, which an always-right drafter delivers mid-run.
  const std::int32_t eos = expected[6];
  const auto first = static_cast<std::size_t>(
      std::find(expected.begin(), expected.end(), eos) - expected.begin());
  const std::vector<std::int32_t> before_eos(expected.begin(),
                                             expected.begin() + static_cast<std::ptrdiff_t>(first));
  REQUIRE(first > 0);  // so that something comes before it
  for (const std::int64_t k : {1, 3, 8}) {
    ScriptedDraft right(script, 40, ScriptedDraft::Mode::kRight);
    DraftModel agreeing(same, SamplingParams{});
    for (DraftSource* drafter : {static_cast<DraftSource*>(&right),
                                 static_cast<DraftSource*>(&agreeing)}) {
      SpeculativeDecoder decoder(target, *drafter, SamplingParams{}, SpeculativeParams{k});
      std::vector<std::int32_t> streamed;
      const SpeculativeGeneration gen =
          decoder.generate(prompt, 30, eos, [&](std::int32_t id) { streamed.push_back(id); });
      CHECK(gen.stopped_at_eos);
      CHECK(gen.ids == before_eos);
      CHECK(streamed == before_eos);
      CHECK(decoder.stats().generated == static_cast<std::int64_t>(first));
    }
  }

  // max_tokens: exactly that many, whatever k.
  for (const std::int64_t max_tokens : {1, 2, 3, 7}) {
    ScriptedDraft right(script, 40, ScriptedDraft::Mode::kRight);
    CacheChecker checker(right, target);
    SpeculativeDecoder decoder(target, checker, SamplingParams{}, SpeculativeParams{8});
    const SpeculativeGeneration gen = decoder.generate(prompt, max_tokens, -1);
    CHECK(gen.ids == std::vector<std::int32_t>(expected.begin(), expected.begin() + max_tokens));
    CHECK_FALSE(gen.stopped_at_eos);
    // One step: max_tokens - 1 drafts and the bonus; no draft at all for 1.
    CHECK(decoder.stats().steps == 1);
    CHECK(checker.calls == (max_tokens > 1 ? 1 : 0));
    if (max_tokens > 1) CHECK(checker.asked == std::vector<std::int64_t>{max_tokens - 1});
  }

  // max_tokens = 0: nothing, and no pass.
  NgramDraft ngram;
  SpeculativeDecoder decoder(target, ngram, SamplingParams{});
  CHECK(decoder.generate(prompt, 0, -1).ids.empty());
  CHECK(decoder.stats().target_passes == 0);

  // Calls continue the stats, and give the same greedy ids; reset() clears.
  const SpeculativeGeneration a = decoder.generate(prompt, 12, -1);
  const SpeculativeGeneration b = decoder.generate(prompt, 12, -1);
  CHECK(a.ids == b.ids);
  CHECK(decoder.stats().generated == 24);
  decoder.reset();
  CHECK(decoder.stats().generated == 0);
  CHECK(decoder.stats().steps == 0);
  CHECK(decoder.stats().accepted_per_step == std::vector<std::int64_t>(5, 0));
}

TEST_CASE("generate checks its arguments before any pass, and the drafter's contract") {
  const ModelConfig cfg = tiny_config();
  const Weights w = random_weights(cfg, 67);
  Model target(cfg, w, 16);
  NgramDraft ngram;
  SpeculativeDecoder decoder(target, ngram, SamplingParams{});
  target.forward(random_ids(3, 40, 68), 0);  // so that a rewind would show

  const std::vector<std::int32_t> ok = random_ids(4, 40, 69);
  std::vector<std::int32_t> out_of_range = ok;
  out_of_range[1] = 40;
  CHECK(contains(thrown<std::invalid_argument>([&] { decoder.generate({}, 4, -1); }),
                 "prompt is empty"));
  CHECK(contains(thrown<std::invalid_argument>([&] { decoder.generate(out_of_range, 4, -1); }),
                 "prompt id 40 at index 1"));
  out_of_range[1] = -3;
  CHECK_THROWS_AS(decoder.generate(out_of_range, 4, -1), std::invalid_argument);
  CHECK(contains(thrown<std::invalid_argument>([&] { decoder.generate(ok, -1, -1); }),
                 "max_tokens must be >= 0"));
  CHECK(contains(thrown<std::invalid_argument>([&] { decoder.generate(ok, 13, -1); }),
                 "exceeds the target's KV cache of 16"));
  CHECK_THROWS_AS(decoder.generate(random_ids(17, 40, 70), 0, -1), std::invalid_argument);
  CHECK(target.kv_cache().seq_len() == 3);
  CHECK(decoder.stats().target_passes == 0);
  // Exactly full is fine.
  CHECK(decoder.generate(ok, 12, -1).ids.size() == 12);

  // Drafters that break the contract, under sampling so that q is read.
  const auto broken = [&](std::function<void(DraftProposal&)> make) {
    BrokenDraft draft(40, std::move(make));
    SpeculativeDecoder bad(target, draft, sampling(1.0f), SpeculativeParams{2});
    return thrown<std::invalid_argument>([&] { bad.generate(ok, 6, -1); });
  };
  CHECK(contains(broken([](DraftProposal& out) { out.tokens = {1, 2, 3}; }),
                 "more than the 2 asked for"));
  CHECK(contains(broken([](DraftProposal& out) { out.tokens = {40}; }), "outside the target's"));
  CHECK(contains(broken([](DraftProposal& out) { out.tokens = {-1}; }), "outside the target's"));
  CHECK(contains(broken([](DraftProposal& out) {
                   out.tokens = {1, 2};
                   out.probs.assign(40, 0.025f);
                 }),
                 "probs has 40 entries"));
  CHECK(contains(broken([](DraftProposal& out) {
                   out.tokens = {1};
                   out.probs.assign(40, 0.0f);
                   out.probs[2] = 1.0f;  // d = 1 was impossible under q
                 }),
                 "q(1)"));
}

// ===========================================================================
// Sampling on a tiny model: the decoder's sequences against the exact ones
// ===========================================================================

namespace {

/// An 8-token vocabulary, so that every 3-token continuation can be
/// enumerated (512) and drawn often enough for a chi-square test.
ModelConfig small_vocab_config() {
  ModelConfig cfg = tiny_config();
  cfg.vocab_size = 8;
  return cfg;
}

constexpr std::int64_t kSmallVocab = 8;
/// Continuations of kDepth ids, kRuns of them per check.
constexpr int kDepth = 3;
constexpr std::int64_t kRuns = 20000;

/// `runs` generations of `depth` ids, counted per sequence.
std::vector<std::int64_t> sequence_counts(SpeculativeDecoder& decoder,
                                          std::span<const std::int32_t> prompt, int depth,
                                          std::int64_t runs) {
  std::vector<std::int64_t> counts(static_cast<std::size_t>(std::pow(kSmallVocab, depth)), 0);
  for (std::int64_t r = 0; r < runs; ++r) {
    const SpeculativeGeneration gen = decoder.generate(prompt, depth, -1);
    REQUIRE(static_cast<int>(gen.ids.size()) == depth);
    ++counts[sequence_index(gen.ids, kSmallVocab)];
  }
  return counts;
}

/// One configuration of the end-to-end sampling test: `runs` speculative
/// generations of `depth` ids with `drafter` against the exact distribution
/// of plain sampling with `params`. If `draft_model` is given, the counts must
/// also fail against the draft's own sequence distribution under
/// `draft_params`: the test has power. Returns the decoder's stats.
SpeculativeStats check_sequences(const char* name, const SamplingParams& params,
                                 DraftSource& drafter, std::int64_t num_draft,
                                 std::span<const std::int32_t> prompt,
                                 Model* draft_model = nullptr,
                                 const SamplingParams& draft_params = {}, int depth = kDepth,
                                 std::int64_t runs = kRuns) {
  const ModelConfig cfg = small_vocab_config();
  const Weights w = spread_weights(cfg, 70);
  Model target(cfg, w, 16);
  Model reference(cfg, w, 16);
  const std::vector<double> exact = sequence_distribution(reference, params, prompt, depth);
  const std::string sequences = std::to_string(depth) + "-token sequences";

  SpeculativeDecoder decoder(target, drafter, params, SpeculativeParams{num_draft});
  const std::vector<std::int64_t> counts = sequence_counts(decoder, prompt, depth, runs);
  check_fits(counts, exact, std::string(name) + ": " + sequences + " against plain sampling");
  const SpeculativeStats& st = decoder.stats();
  check_stats_consistent(st, prompt.size() > 1 ? runs : 0, runs * depth);
  double entropy = 0.0;
  for (const double v : exact) {
    if (v > 0.0) entropy -= v * std::log(v);
  }
  MESSAGE(std::string(name) << ": " << describe(fit(counts, exact)) << "; perplexity "
                            << std::exp(entropy) << "; acceptance " << st.acceptance_rate()
                            << " (" << st.accepted << " of " << st.proposed << "), "
                            << st.tokens_per_step() << " tokens per step");
  if (draft_model != nullptr) {
    const std::vector<double> drafts =
        sequence_distribution(*draft_model, draft_params, prompt, depth);
    check_rejects(counts, drafts, std::string(name) + ": against the draft's own " + sequences);
  }
  return st;
}

}  // namespace

TEST_CASE("sampling: a draft model with other weights, at temperature 1" * doctest::skip(kTsan)) {
  const ModelConfig cfg = small_vocab_config();
  Model draft_model(cfg, spread_weights(cfg, 71), 16);
  Model draft_reference(cfg, spread_weights(cfg, 71), 16);
  const SamplingParams draft_params = sampling(1.0f, 0, 1.0f, 1.0f, 5);
  DraftModel draft(draft_model, draft_params);
  check_sequences("T = 1, other weights, k = 2", sampling(1.0f, 0, 1.0f, 1.0f, 6), draft, 2,
                  std::vector<std::int32_t>{1, 5, 2}, &draft_reference, draft_params);
}

TEST_CASE("sampling: top-k and top-p, with an unfiltered draft proposing outside them" *
          doctest::skip(kTsan)) {
  const ModelConfig cfg = small_vocab_config();
  Model draft_model(cfg, spread_weights(cfg, 72), 16);
  DraftModel draft(draft_model, sampling(1.3f, 0, 1.0f, 1.0f, 7));
  check_sequences("T = 0.8, top-k 5, top-p 0.9, k = 2", sampling(0.8f, 5, 0.9f, 1.0f, 8), draft,
                  2, std::vector<std::int32_t>{3, 0, 6});
}

TEST_CASE("sampling: a repetition penalty, with a sampling draft model of other weights" *
          doctest::skip(kTsan)) {
  // The penalty makes row i's p depend on its history, the context plus the
  // drafts accepted before it, and the draft's own q on the drafts before
  // it. Unlike an n-gram draft, which only copies ids the context already
  // holds, a draft model proposes ids the history may not have penalized
  // yet, so a row verified with the wrong history draws from the wrong p.
  const ModelConfig cfg = small_vocab_config();
  Model draft_model(cfg, spread_weights(cfg, 71), 16);
  Model draft_reference(cfg, spread_weights(cfg, 71), 16);
  const SamplingParams draft_params = sampling(1.0f, 0, 1.0f, 2.0f, 17);
  DraftModel draft(draft_model, draft_params);
  check_sequences("T = 1, penalty 2, other weights, k = 2", sampling(1.0f, 0, 1.0f, 2.0f, 18),
                  draft, 2, std::vector<std::int32_t>{1, 5, 2}, &draft_reference, draft_params);
  Model mild_model(cfg, spread_weights(cfg, 72), 16);
  DraftModel mild(mild_model, sampling(0.9f, 0, 1.0f, 1.3f, 19));
  check_sequences("T = 0.9, penalty 1.3, other weights, k = 2", sampling(0.9f, 0, 1.0f, 1.3f, 20),
                  mild, 2, std::vector<std::int32_t>{4, 4, 6});
}

TEST_CASE("sampling: four ids at k = 3, so that a step tests a third draft" *
          doctest::skip(kTsan)) {
  // Every case above drafts at most two tokens per step. With four ids and
  // k = 3 the first step drafts three, and the third is tested against its
  // own p and q rows: 4096 sequences, twice the runs.
  const ModelConfig cfg = small_vocab_config();
  Model draft_model(cfg, spread_weights(cfg, 71), 16);
  Model draft_reference(cfg, spread_weights(cfg, 71), 16);
  const SamplingParams draft_params = sampling(1.0f, 0, 1.0f, 1.0f, 21);
  DraftModel draft(draft_model, draft_params);
  const SpeculativeStats st =
      check_sequences("T = 1, other weights, k = 3, 4 ids", sampling(1.0f, 0, 1.0f, 1.0f, 22),
                      draft, 3, std::vector<std::int32_t>{1, 5, 2}, &draft_reference,
                      draft_params, 4, 2 * kRuns);
  MESSAGE("third drafts tested " << st.tested_at[2] << " times, accepted " << st.accepted_at[2]);
  CHECK(st.tested_at[2] >= kRuns / 4);
}

TEST_CASE("sampling: one-hot drafts, from n-grams and from a greedy draft model" *
          doctest::skip(kTsan)) {
  // n-gram drafts copy ids from the context, so a repetition penalty
  // penalizes them already; the case above is the one where the history
  // changes which ids are penalized.
  NgramDraft ngram(2, 1);
  check_sequences("T = 1, penalty 1.3, n-gram, k = 2", sampling(1.0f, 0, 1.0f, 1.3f, 9), ngram, 2,
                  std::vector<std::int32_t>{3, 1, 3, 1, 3});
  const ModelConfig cfg = small_vocab_config();
  Model draft_model(cfg, spread_weights(cfg, 73), 16);
  DraftModel greedy_draft(draft_model, SamplingParams{});
  check_sequences("T = 1.2, top-p 0.8, greedy draft model, k = 1",
                  sampling(1.2f, 0, 0.8f, 1.0f, 10), greedy_draft, 1,
                  std::vector<std::int32_t>{7, 4});
}

TEST_CASE("sampling: a one-token prompt, and a draft that agrees with the target" *
          doctest::skip(kTsan)) {
  const ModelConfig cfg = small_vocab_config();
  Model same(cfg, spread_weights(cfg, 70), 16);
  DraftModel draft(same, sampling(0.7f, 0, 1.0f, 1.0f, 11));
  check_sequences("T = 0.7, the target's own weights, k = 2", sampling(0.7f, 0, 1.0f, 1.0f, 12),
                  draft, 2, std::vector<std::int32_t>{2});
}

TEST_CASE("sampling: the first draft is accepted at exactly 1 - TV(p, q)" * doctest::skip(kTsan)) {
  // With max_tokens = 2, the first step asks for exactly one draft, and only
  // a fully accepted step can end the run: tested_at[0] counts first drafts
  // only, and accepted_at[0] those accepted. p and q are both known exactly.
  const ModelConfig cfg = small_vocab_config();
  const Weights w = spread_weights(cfg, 70);
  const std::vector<std::int32_t> prompt{1, 5, 2};
  const SamplingParams params = sampling(1.0f, 0, 1.0f, 1.0f, 13);
  Model reference(cfg, w, 16);
  std::vector<float> p(kSmallVocab);
  Sampler(params).distribution(reference.forward(prompt, 0), prompt, p);

  const auto run = [&](DraftSource& drafter, double expected, const std::string& label) {
    Model target(cfg, w, 16);
    SpeculativeDecoder decoder(target, drafter, params, SpeculativeParams{4});
    const std::vector<std::int64_t> counts = sequence_counts(decoder, prompt, 2, kRuns);
    REQUIRE(decoder.stats().tested_at[0] == kRuns);
    check_rate(decoder.stats().accepted_at[0], kRuns, expected, label);
    check_fits(counts, sequence_distribution(reference, params, prompt, 2),
               label + ": 2-token sequences");
  };

  // A sampling draft model: 1 - TV(p, q).
  const Weights dw = spread_weights(cfg, 74);
  const SamplingParams draft_params = sampling(1.0f, 0, 1.0f, 1.0f, 14);
  Model draft_reference(cfg, dw, 16);
  std::vector<float> q(kSmallVocab);
  Sampler(draft_params).distribution(draft_reference.forward(prompt, 0), prompt, q);
  Model draft_model(cfg, dw, 16);
  DraftModel draft(draft_model, draft_params);
  MESSAGE("draft model: 1 - TV(p, q) = " << overlap(p, q));
  run(draft, overlap(p, q), "draft model");

  // A greedy draft model: its argmax d, accepted at p(d).
  Model greedy_model(cfg, dw, 16);
  DraftModel greedy_draft(greedy_model, SamplingParams{});
  const auto d = static_cast<std::size_t>(std::max_element(q.begin(), q.end()) - q.begin());
  run(greedy_draft, p[d], "greedy draft model");

  // n-gram: [1 5 2 5] proposes 2, what followed the earlier 5; accepted at
  // p(2), with p after that prompt.
  NgramDraft ngram;
  const std::vector<std::int32_t> repeat{1, 5, 2, 5};
  std::vector<float> p_repeat(kSmallVocab);
  Sampler(params).distribution(reference.forward(repeat, 0), repeat, p_repeat);
  Model target(cfg, w, 16);
  SpeculativeDecoder decoder(target, ngram, params, SpeculativeParams{4});
  for (std::int64_t r = 0; r < kRuns; ++r) decoder.generate(repeat, 2, -1);
  REQUIRE(decoder.stats().tested_at[0] == kRuns);
  check_rate(decoder.stats().accepted_at[0], kRuns, p_repeat[2], "n-gram");
}

TEST_CASE("sampling: draft and decoder made from one set of params, as minillm --draft does" *
          doctest::skip(kTsan)) {
  // The CLI hands the DraftModel and the decoder the same SamplingParams,
  // seed included. The rejection rule is exact only if the uniform that tests
  // a draft is independent of the draw that made it: had both RNGs been
  // seeded alike, the first draft's index and its test's u would come from
  // the same mt19937_64 output. A fresh pair per run, seeded with the run's
  // number, as one CLI invocation per seed would be.
  const ModelConfig cfg = small_vocab_config();
  const Weights w = spread_weights(cfg, 70);
  const std::vector<std::int32_t> prompt{1, 5, 2};
  const SamplingParams base = sampling(1.0f);
  Model target(cfg, w, 16);
  Model reference(cfg, w, 16);
  Model draft_model(cfg, spread_weights(cfg, 71), 16);
  const std::vector<double> exact = sequence_distribution(reference, base, prompt, kDepth);
  std::vector<float> p(kSmallVocab);
  std::vector<float> q(kSmallVocab);
  Sampler(base).distribution(reference.forward(prompt, 0), prompt, p);
  Sampler(base).distribution(draft_model.forward(prompt, 0), prompt, q);

  std::vector<std::int64_t> counts(exact.size(), 0);
  std::int64_t first_accepted = 0;
  for (std::int64_t r = 0; r < kRuns; ++r) {
    SamplingParams params = base;
    params.seed = static_cast<std::uint64_t>(r);
    DraftModel draft(draft_model, params);
    SpeculativeDecoder decoder(target, draft, params, SpeculativeParams{4});
    const SpeculativeGeneration gen = decoder.generate(prompt, kDepth, -1);
    REQUIRE(static_cast<int>(gen.ids.size()) == kDepth);
    ++counts[sequence_index(gen.ids, kSmallVocab)];
    // The first step drafts two tokens. Only a rejection of the first leaves
    // a second step, which tests a first draft again.
    if (decoder.stats().tested_at[0] == 1) ++first_accepted;
  }
  check_fits(counts, exact, "shared params: 3-token sequences against plain sampling");
  check_rate(first_accepted, kRuns, overlap(p, q), "shared params: the first draft's acceptance");
  MESSAGE("shared params: " << describe(fit(counts, exact)) << "; first draft accepted "
                            << first_accepted << " of " << kRuns << ", 1 - TV(p, q) = "
                            << overlap(p, q));
}

// ===========================================================================
// Adversarial drafters, p == q, and speculation on paged sequences
// ===========================================================================

namespace {

/// What plain generation (src/cli/generate.h) returns given `greedy`, the
/// first max_tokens greedy ids, and `eos`: the ids before the first eos, and
/// whether there was one.
SpeculativeGeneration plain_with_eos(std::span<const std::int32_t> greedy, std::int32_t eos) {
  SpeculativeGeneration g;
  for (const std::int32_t id : greedy) {
    if (id == eos) {
      g.stopped_at_eos = true;
      break;
    }
    g.ids.push_back(id);
  }
  return g;
}

/// Drafters that know the answer and misuse it. `script` is the prompt plus
/// the target's greedy continuation. Every kind checks that each context it
/// is shown is a prefix of the script (the decoder's context is plain
/// greedy's) and that the step it drafts for stays inside the run:
/// context.size() + max_tokens <= `end`, the run's last position, so that
/// the verification pass writes no position past it.
class AdversarialDraft : public DraftSource {
 public:
  enum class Kind {
    kRight,      ///< the script's next ids: every draft accepted
    kWrong,      ///< the id after each right one: every first draft rejected
    kDepth,      ///< right for r ids, then wrong, r = 0, 1, 2, ... by call: every depth rejects
    kGarbage,    ///< 0 to max_tokens random ids, from its own RNG
    kEmpty,      ///< nothing, ever: every step a plain decode step
    kEosSpam,    ///< the eos id (0 when there is none), max_tokens times
    kEosInside,  ///< right ids, with the eos id at depth r = 0, 1, 2, ... by call
  };

  AdversarialDraft(Kind kind, std::vector<std::int32_t> script, std::int64_t vocab,
                   std::int32_t eos, std::int64_t end, std::uint64_t seed = 1)
      : kind_(kind),
        script_(std::move(script)),
        vocab_(vocab),
        spam_(eos >= 0 ? eos : 0),
        end_(end),
        seed_(seed),
        rng_(seed) {}

  std::int64_t vocab_size() const override { return vocab_; }

  void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
               DraftProposal& out) override {
    REQUIRE(context.size() < script_.size());
    CHECK(std::equal(context.begin(), context.end(), script_.begin()));
    CHECK(static_cast<std::int64_t>(context.size()) + max_tokens <= end_);
    out.tokens.clear();
    out.probs.clear();
    out.forward_passes = 0;
    const std::size_t at = context.size();
    const auto right = [&](std::int64_t i) {
      const std::size_t pos = at + static_cast<std::size_t>(i);
      return pos < script_.size() ? script_[pos] : 0;
    };
    const auto wrong = [&](std::int64_t i) {
      return static_cast<std::int32_t>((right(i) + 1) % vocab_);
    };
    const std::int64_t r = calls_++ % (max_tokens + 1);
    if (kind_ == Kind::kGarbage) {
      const auto n = static_cast<std::int64_t>(rng_() % static_cast<std::uint64_t>(max_tokens + 1));
      for (std::int64_t i = 0; i < n; ++i) {
        const std::uint64_t id = rng_() % static_cast<std::uint64_t>(vocab_);
        out.tokens.push_back(static_cast<std::int32_t>(id));
      }
      return;
    }
    for (std::int64_t i = 0; i < max_tokens; ++i) {
      switch (kind_) {
        case Kind::kRight: out.tokens.push_back(right(i)); break;
        case Kind::kWrong: out.tokens.push_back(wrong(i)); break;
        case Kind::kDepth: out.tokens.push_back(i < r ? right(i) : wrong(i)); break;
        case Kind::kEosSpam: out.tokens.push_back(spam_); break;
        case Kind::kEosInside: out.tokens.push_back(i == r ? spam_ : right(i)); break;
        default: return;  // kEmpty
      }
    }
  }

  void reset() override {
    calls_ = 0;
    rng_.seed(seed_);
  }

 private:
  Kind kind_;
  std::vector<std::int32_t> script_;
  std::int64_t vocab_;
  std::int32_t spam_;
  std::int64_t end_;
  std::uint64_t seed_;
  std::mt19937_64 rng_;
  std::int64_t calls_ = 0;
};

using Kind = AdversarialDraft::Kind;

constexpr std::pair<const char*, Kind> kAdversaries[] = {
    {"always right", Kind::kRight},     {"always wrong", Kind::kWrong},
    {"wrong at depth r", Kind::kDepth}, {"random ids", Kind::kGarbage},
    {"no drafts", Kind::kEmpty},        {"eos only", Kind::kEosSpam},
    {"eos at depth r", Kind::kEosInside}};

}  // namespace

TEST_CASE("greedy with adversarial drafters is plain greedy: eos anywhere, up to the cache's end") {
  // Every adversary above, a draft model and the n-gram drafter, at k from 1
  // to 31, with eos as: none; an id greedy never produces (which the eos
  // drafters propose, and which must always be rejected); greedy's first id
  // (nothing is generated); its sixth; and its last (the run stops one id
  // short). Twice: with room to spare in the target's cache, and with a
  // cache of exactly prompt + max_tokens positions, which the drafters'
  // bound check and the decoder's own then pin to the last position. The
  // ids, the eos flag and the streamed ids must be plain generation's.
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 60);
  const std::int64_t vocab = cfg.vocab_size;
  Model reference(cfg, w, 64);
  constexpr std::int64_t kTokens = 24;

  for (const std::vector<std::int32_t>& prompt :
       {random_ids(6, 40, 62), std::vector<std::int32_t>{17}}) {
    const auto n_prompt = static_cast<std::int64_t>(prompt.size());
    const std::vector<std::int32_t> greedy = plain_greedy(reference, prompt, kTokens);
    std::vector<std::int32_t> script = prompt;
    script.insert(script.end(), greedy.begin(), greedy.end());
    std::int32_t absent = -1;
    for (std::int32_t id = 0; id < vocab && absent < 0; ++id) {
      if (std::find(greedy.begin(), greedy.end(), id) == greedy.end()) absent = id;
    }
    REQUIRE(absent >= 0);
    const std::int32_t eos_ids[] = {-1, absent, greedy[0], greedy[5], greedy[kTokens - 1]};
    const std::int64_t end = n_prompt + kTokens - 1;

    for (const bool tight : {false, true}) {
      const std::int64_t capacity = tight ? n_prompt + kTokens : 64;
      Model target(cfg, w, capacity);
      Model draft_model(cfg, w, capacity);
      for (const std::int32_t eos : eos_ids) {
        const SpeculativeGeneration expected = plain_with_eos(greedy, eos);
        for (const std::int64_t k : {1, 2, 3, 5, 8, 31}) {
          std::vector<std::pair<std::string, std::unique_ptr<DraftSource>>> drafters;
          for (const auto& [name, kind] : kAdversaries) {
            drafters.emplace_back(
                name, std::make_unique<AdversarialDraft>(kind, script, vocab, eos, end, 9));
          }
          drafters.emplace_back("draft model",
                                std::make_unique<DraftModel>(draft_model, SamplingParams{}));
          drafters.emplace_back("n-gram", std::make_unique<NgramDraft>(2, 1));
          for (const auto& [name, drafter] : drafters) {
            const std::string label = name + ", k = " + std::to_string(k) + ", eos " +
                                      std::to_string(eos) + ", prompt of " +
                                      std::to_string(n_prompt) +
                                      (tight ? ", cache of prompt + max_tokens" : "");
            CAPTURE(label);
            SpeculativeDecoder decoder(target, *drafter, SamplingParams{}, SpeculativeParams{k});
            std::vector<std::int32_t> streamed;
            const SpeculativeGeneration gen =
                decoder.generate(prompt, kTokens, eos, [&](std::int32_t id) {
                  CHECK(id != eos);
                  streamed.push_back(id);
                });
            if (expected.ids.empty()) {
              CHECK(gen.ids.empty());  // eos first: assert_equal refuses empty comparisons
            } else {
              assert_equal(gen.ids, expected.ids, label);
            }
            CHECK(gen.stopped_at_eos == expected.stopped_at_eos);
            CHECK(streamed == gen.ids);
            CHECK(target.kv_cache().seq_len() <= end);

            const SpeculativeStats& st = decoder.stats();
            const auto n_ids = static_cast<std::int64_t>(gen.ids.size());
            const std::int64_t emitted = n_ids + (gen.stopped_at_eos ? 1 : 0);
            check_stats_consistent(st, n_prompt > 1 ? 1 : 0, n_ids);
            if (name == "always right" && !gen.stopped_at_eos) CHECK(st.accepted == st.proposed);
            if (name == "always wrong" || name == "no drafts" ||
                (name == "eos only" && eos == absent)) {
              // Nothing accepted: one id (or the eos) per step, as plain decoding.
              CHECK(st.accepted == 0);
              CHECK(st.steps == emitted);
            }
            if (name == "no drafts") CHECK(st.proposed == 0);
          }
        }
      }
    }
  }
}

namespace {

/// Where a speculative run keeps the target's keys and values.
class TargetCache {
 public:
  virtual ~TargetCache() = default;
  /// The step's verification pass: forward_all() of `tokens` at `start`.
  virtual std::span<const float> verify(std::span<const std::int32_t> tokens,
                                        std::int64_t start) = 0;
  /// Drops positions from `len` on: the rollback of rejected drafts.
  virtual void rollback(std::int64_t len) = 0;
  virtual std::int64_t length() const = 0;
};

/// The model's own KVCache, as SpeculativeDecoder uses it.
class OwnCache final : public TargetCache {
 public:
  explicit OwnCache(Model& model) : model_(model) {}
  std::span<const float> verify(std::span<const std::int32_t> tokens,
                                std::int64_t start) override {
    return model_.forward_all(tokens, start);
  }
  void rollback(std::int64_t len) override { model_.kv_cache().set_seq_len(len); }
  std::int64_t length() const override { return model_.kv_cache().seq_len(); }

 private:
  Model& model_;
};

/// One sequence of a PagedKVCache: verification through the paged
/// forward_all(), rollback by truncate().
class PagedSequence final : public TargetCache {
 public:
  PagedSequence(Model& model, PagedKVCache& cache, SeqId seq)
      : model_(model), cache_(cache), seq_(seq) {}
  std::span<const float> verify(std::span<const std::int32_t> tokens,
                                std::int64_t start) override {
    return model_.forward_all(cache_, seq_, tokens, start);
  }
  void rollback(std::int64_t len) override { cache_.truncate(seq_, len); }
  std::int64_t length() const override { return cache_.length(seq_); }

 private:
  Model& model_;
  PagedKVCache& cache_;
  SeqId seq_;
};

/// SpeculativeDecoder::generate's greedy loop (speculative.h, steps 1-5,
/// without eos) written out against a TargetCache, one step per call: what
/// a paged speculative decoder does, and steps of several runs can
/// interleave on one paged cache. Keeps every verification row, for
/// bit-for-bit comparisons. The cache must hold prompt[0, N - 1) at the
/// start, as after SpeculativeDecoder's prefill.
class GreedySteps {
 public:
  GreedySteps(TargetCache& cache, DraftSource& draft, std::int64_t vocab, std::int64_t k,
              std::span<const std::int32_t> prompt, std::int64_t max_tokens)
      : context(prompt.begin(), prompt.end()),
        cache_(cache),
        draft_(draft),
        vocab_(vocab),
        k_(k),
        max_tokens_(max_tokens),
        done_(max_tokens == 0) {}

  bool done() const { return done_; }

  void step() {
    REQUIRE_FALSE(done_);
    const auto n = static_cast<std::int64_t>(context.size());
    REQUIRE(cache_.length() == n - 1);
    const std::int64_t asked =
        std::min(k_, max_tokens_ - static_cast<std::int64_t>(ids.size()) - 1);
    proposal_.tokens.clear();
    proposal_.probs.clear();
    if (asked > 0) draft_.propose(context, asked, proposal_);
    const auto kk = static_cast<std::int64_t>(proposal_.tokens.size());
    REQUIRE(kk <= std::max<std::int64_t>(asked, 0));

    std::vector<std::int32_t> verify{context.back()};
    verify.insert(verify.end(), proposal_.tokens.begin(), proposal_.tokens.end());
    const std::span<const float> r = cache_.verify(verify, n - 1);
    rows.insert(rows.end(), r.begin(), r.end());
    ++steps;
    proposed += kk;

    std::int64_t acc = 0;
    std::int32_t own = -1;
    for (std::int64_t i = 0; i < kk; ++i) {
      const std::int32_t best = choose(r, i);
      if (best != proposal_.tokens[static_cast<std::size_t>(i)]) {
        own = best;
        break;
      }
      ++acc;
      emit(best);
    }
    if (acc == kk) own = choose(r, kk);
    accepted += acc;
    cache_.rollback(n + acc);
    emit(own);
  }

  void run() {
    while (!done_) step();
  }

  std::vector<std::int32_t> context;  ///< the prompt and every id generated
  std::vector<std::int32_t> ids;
  std::vector<float> rows;  ///< every verification pass's rows, in order
  std::int64_t steps = 0;
  std::int64_t proposed = 0;
  std::int64_t accepted = 0;

 private:
  /// sample()'s argmax of row i, as the decoder's greedy verify() takes it.
  std::int32_t choose(std::span<const float> r, std::int64_t i) {
    const auto row =
        r.subspan(static_cast<std::size_t>(i * vocab_), static_cast<std::size_t>(vocab_));
    scratch_.assign(row.begin(), row.end());
    return greedy_.sample(scratch_, context);
  }

  void emit(std::int32_t id) {
    ids.push_back(id);
    context.push_back(id);
    done_ = static_cast<std::int64_t>(ids.size()) == max_tokens_;
  }

  TargetCache& cache_;
  DraftSource& draft_;
  std::int64_t vocab_;
  std::int64_t k_;
  std::int64_t max_tokens_;
  bool done_;
  DraftProposal proposal_;
  Sampler greedy_{SamplingParams{}};
  std::vector<float> scratch_;
};

/// Invariants 1 and 2 of paged_kv_cache.h over `live`, which must be every
/// live sequence: each block table holds ceil(length / block_size) blocks,
/// each block's refcount is the number of table entries naming it, and
/// free_blocks() counts the blocks that no table names. "" if they hold.
std::string table_error(const PagedKVCache& cache, const std::vector<SeqId>& live) {
  const std::int64_t bs = cache.block_size();
  std::vector<std::int32_t> refs(static_cast<std::size_t>(cache.n_blocks()), 0);
  for (const SeqId s : live) {
    const std::int64_t len = cache.length(s);
    const std::span<const BlockId> table = cache.block_table(s);
    if (static_cast<std::int64_t>(table.size()) != (len + bs - 1) / bs) {
      return "sequence " + std::to_string(s) + " has " + std::to_string(table.size()) +
             " blocks for " + std::to_string(len) + " positions";
    }
    for (const BlockId b : table) ++refs[static_cast<std::size_t>(b)];
  }
  std::int64_t free = 0;
  for (BlockId b = 0; b < cache.n_blocks(); ++b) {
    const std::int32_t r = refs[static_cast<std::size_t>(b)];
    if (cache.allocator().refcount(b) != r) {
      return "block " + std::to_string(b) + " has refcount " +
             std::to_string(cache.allocator().refcount(b)) + " but " + std::to_string(r) +
             " table entries";
    }
    free += r == 0 ? 1 : 0;
  }
  if (cache.free_blocks() != free) return "free_blocks() is not the unreferenced blocks";
  return {};
}

/// Every layer's keys and values of `seq`, gathered, one after the other.
std::vector<float> gathered(const PagedKVCache& cache, SeqId seq) {
  std::vector<float> all;
  const std::int64_t len = cache.length(seq);
  if (len == 0) return all;
  for (std::int64_t l = 0; l < cache.n_layers(); ++l) {
    Tensor k = Tensor::empty(Shape{len, cache.n_kv_heads(), cache.head_dim()});
    Tensor v = Tensor::empty(Shape{len, cache.n_kv_heads(), cache.head_dim()});
    cache.gather(seq, l, k, v);
    all.insert(all.end(), k.f32(), k.f32() + k.numel());
    all.insert(all.end(), v.f32(), v.f32() + v.numel());
  }
  return all;
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

TEST_CASE("greedy speculation on paged forks: rollback, copy on write, commits keep invariants") {
  // SpeculativeDecoder runs on the target's own cache. Here its greedy loop
  // (GreedySteps, checked against the decoder first) runs on paged
  // sequences, as a serving engine would: a parent sequence holds the prompt
  // and one fork per drafter — always right, always wrong, wrong at every
  // depth in turn, random, n-gram, a draft model — speculates from it, the
  // forks taking turns step by step so that each writes while the others
  // still share the parent's blocks. After every step: invariants 1 and 2
  // over every live sequence, the parent untouched, and each fork holding
  // exactly its context but the last id. At the end: each fork's ids are
  // plain greedy's and its verification rows bit for bit those of the same
  // run on the model's own cache; the parent's keys and values never moved;
  // and without prefix caching there was exactly one copy on write per fork,
  // of the parent's partly filled last block.
  //
  // With prefix caching each verification pass commits the blocks it
  // filled, rejected drafts and all, so a rollback can end inside a cached
  // block, which the next pass must copy before writing (the test checks
  // that this happened). Afterwards a newcomer that takes the prompt from
  // the prefix cache speculates to the same ids, and one that takes the
  // whole generated context reads keys and values of exactly those tokens:
  // never a cached block of rejected drafts.
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 60);
  const std::int64_t vocab = cfg.vocab_size;
  Model target(cfg, w, 64);
  Model own(cfg, w, 64);
  Model reference(cfg, w, 64);
  constexpr std::int64_t kTokens = 30;
  constexpr int kDrafters = 6;
  const char* const names[kDrafters] = {"always right", "always wrong", "wrong at depth r",
                                        "random ids",   "n-gram",       "draft model"};
  const std::int64_t ks[kDrafters] = {4, 3, 8, 31, 2, 1};
  std::int64_t copies_past_forks = 0;

  for (const std::vector<std::int32_t>& prompt :
       {random_ids(9, 40, 63), std::vector<std::int32_t>{1, 2, 3, 4, 1, 2, 3, 4, 1, 2},
        random_ids(1, 40, 64)}) {
    const auto n_prompt = static_cast<std::int64_t>(prompt.size());
    const std::span<const std::int32_t> prefill =
        std::span(prompt).first(static_cast<std::size_t>(n_prompt - 1));
    const std::vector<std::int32_t> expected = plain_greedy(reference, prompt, kTokens);
    std::vector<std::int32_t> script = prompt;
    script.insert(script.end(), expected.begin(), expected.end());
    const std::int64_t end = n_prompt + kTokens - 1;

    std::vector<std::unique_ptr<Model>> draft_models;  // DraftModel's models, kept alive
    // A fresh drafter of kind i: the same proposals every time one is made.
    const auto make_drafter = [&](int i) -> std::unique_ptr<DraftSource> {
      const Kind kinds[] = {Kind::kRight, Kind::kWrong, Kind::kDepth, Kind::kGarbage};
      if (i < 4) return std::make_unique<AdversarialDraft>(kinds[i], script, vocab, -1, end, 5);
      if (i == 4) return std::make_unique<NgramDraft>();
      draft_models.push_back(std::make_unique<Model>(cfg, w, 64));
      return std::make_unique<DraftModel>(*draft_models.back(), SamplingParams{});
    };

    // The reference runs, on the model's own cache, and the decoder's.
    std::vector<std::vector<float>> own_rows;
    for (int i = 0; i < kDrafters; ++i) {
      const std::string label = std::string(names[i]) + ", prompt of " + std::to_string(n_prompt);
      own.reset();
      if (n_prompt > 1) own.forward(prefill, 0);
      const std::unique_ptr<DraftSource> drafter = make_drafter(i);
      OwnCache cache(own);
      GreedySteps run(cache, *drafter, vocab, ks[i], prompt, kTokens);
      run.run();
      assert_equal(run.ids, expected, label + ": own cache");
      own_rows.push_back(run.rows);

      const std::unique_ptr<DraftSource> again = make_drafter(i);
      SpeculativeDecoder decoder(own, *again, SamplingParams{}, SpeculativeParams{ks[i]});
      const SpeculativeGeneration gen = decoder.generate(prompt, kTokens, -1);
      CHECK(gen.ids == run.ids);
      CHECK(decoder.stats().steps == run.steps);
      CHECK(decoder.stats().proposed == run.proposed);
      CHECK(decoder.stats().accepted == run.accepted);
    }

    for (const std::int64_t bs : {1, 3, 7, 16}) {
      for (const bool prefix_caching : {false, true}) {
        const std::string label = "prompt of " + std::to_string(n_prompt) + ", block_size " +
                                  std::to_string(bs) + (prefix_caching ? ", prefix caching" : "");
        CAPTURE(label);
        const std::int64_t per_sequence = (n_prompt + kTokens + bs - 1) / bs;
        PagedKVCache cache =
            PagedKVCache::for_model(cfg, bs, (kDrafters + 3) * per_sequence + 4, prefix_caching);
        const SeqId parent = cache.create();
        if (n_prompt > 1) target.forward(cache, parent, prefill, 0);
        const std::vector<std::int32_t> parent_tokens(cache.tokens(parent).begin(),
                                                      cache.tokens(parent).end());
        const std::vector<BlockId> parent_table(cache.block_table(parent).begin(),
                                                cache.block_table(parent).end());
        const std::vector<float> parent_kv = gathered(cache, parent);

        std::vector<SeqId> live{parent};
        std::vector<std::unique_ptr<DraftSource>> drafters;
        std::vector<std::unique_ptr<PagedSequence>> sequences;
        std::vector<std::unique_ptr<GreedySteps>> runs;
        for (int i = 0; i < kDrafters; ++i) {
          live.push_back(cache.fork(parent));
          drafters.push_back(make_drafter(i));
          sequences.push_back(std::make_unique<PagedSequence>(target, cache, live.back()));
          runs.push_back(std::make_unique<GreedySteps>(*sequences.back(), *drafters.back(), vocab,
                                                       ks[i], prompt, kTokens));
        }
        for (bool any = true; any;) {
          any = false;
          for (int i = 0; i < kDrafters; ++i) {
            GreedySteps& run = *runs[static_cast<std::size_t>(i)];
            if (run.done()) continue;
            any = true;
            run.step();
            const SeqId s = live[static_cast<std::size_t>(i) + 1];
            const std::string error = table_error(cache, live);
            REQUIRE_MESSAGE(error.empty(), names[i] << ", step " << run.steps << ": " << error);
            REQUIRE(std::equal(cache.tokens(parent).begin(), cache.tokens(parent).end(),
                               parent_tokens.begin(), parent_tokens.end()));
            REQUIRE(std::equal(cache.block_table(parent).begin(), cache.block_table(parent).end(),
                               parent_table.begin(), parent_table.end()));
            REQUIRE(cache.length(s) == static_cast<std::int64_t>(run.context.size()) - 1);
            REQUIRE(std::equal(cache.tokens(s).begin(), cache.tokens(s).end(),
                               run.context.begin(), run.context.end() - 1));
          }
        }
        for (int i = 0; i < kDrafters; ++i) {
          const GreedySteps& run = *runs[static_cast<std::size_t>(i)];
          assert_equal(run.ids, expected, std::string(names[i]) + ": paged fork");
          CHECK_MESSAGE(same_bits(run.rows, own_rows[static_cast<std::size_t>(i)]),
                        names[i] << ": the paged fork's verification rows are not the own cache's");
        }
        CHECK(same_bits(gathered(cache, parent), parent_kv));
        const std::int64_t shared_tail = n_prompt > 1 && (n_prompt - 1) % bs != 0 ? 1 : 0;
        const std::int64_t copies = cache.stats().cow_copies;
        if (prefix_caching) {
          CHECK(copies >= kDrafters * shared_tail);
          copies_past_forks += copies - kDrafters * shared_tail;
        } else {
          CHECK(copies == kDrafters * shared_tail);
        }

        if (prefix_caching) {
          // A newcomer with the prompt: the parent's full blocks, at least.
          const SeqId b = cache.create_with_prefix(prompt);
          live.push_back(b);
          const std::int64_t m = cache.length(b);
          CHECK(m <= n_prompt - 1);
          CHECK(m >= (n_prompt - 1) / bs * bs);
          if (m < n_prompt - 1) {
            target.forward(cache, b, prefill.subspan(static_cast<std::size_t>(m)), m);
          }
          const std::unique_ptr<DraftSource> drafter = make_drafter(3);
          PagedSequence sequence(target, cache, b);
          GreedySteps run(sequence, *drafter, vocab, 4, prompt, kTokens);
          run.run();
          assert_equal(run.ids, expected, "a prefix-cache newcomer");
          CHECK(table_error(cache, live).empty());

          // A newcomer with the whole context reads the keys and values of
          // those very tokens from the cache: within the matmuls'
          // reassociation of the same positions computed in one pass.
          const std::vector<std::int32_t>& context = runs.front()->context;
          const SeqId c = cache.create_with_prefix(context);
          live.push_back(c);
          const std::int64_t mc = cache.length(c);
          CHECK(mc >= bs);
          own.reset();
          own.forward(std::span(context).first(static_cast<std::size_t>(mc)), 0);
          for (std::int64_t l = 0; l < cfg.num_hidden_layers; ++l) {
            Tensor k = Tensor::empty(Shape{mc, cfg.num_key_value_heads, cfg.head_dim});
            Tensor v = Tensor::empty(Shape{mc, cfg.num_key_value_heads, cfg.head_dim});
            cache.gather(c, l, k, v);
            assert_allclose(k, own.kv_cache().k(l, mc).copy_contiguous(), tol::kProjection,
                            "cached keys of the generated context, layer " + std::to_string(l));
            assert_allclose(v, own.kv_cache().v(l, mc).copy_contiguous(), tol::kProjection,
                            "cached values of the generated context, layer " + std::to_string(l));
          }
        }

        // Erasing everything but the parent leaves it as it was.
        for (std::size_t i = 1; i < live.size(); ++i) cache.erase(live[i]);
        live.resize(1);
        CHECK(table_error(cache, live).empty());
        for (const BlockId blk : cache.block_table(parent)) {
          CHECK(cache.allocator().refcount(blk) == 1);
        }
        CHECK(cache.free_blocks() ==
              cache.n_blocks() - static_cast<std::int64_t>(cache.block_table(parent).size()));
        CHECK(same_bits(gathered(cache, parent), parent_kv));
      }
    }
  }
  // Rollbacks into committed blocks, and the copies they force, happened.
  CHECK(copies_past_forks > 0);
}

namespace {

/// Draws each draft from the target's distribution exactly as the decoder's
/// verification pass will compute it, so that every q_i is p_i bit for bit
/// and the rejection rule cannot reject: u * q(d) < p(d) = q(d) for every
/// u < 1.
///
/// A row of a pass depends on the keys before the pass, on the pass's own
/// tokens up to that row and, for its last bits, on the pass's shape (how
/// the matmuls tile it); not on the tokens after it. So the drafter runs a
/// copy of the target through the target's very passes: the decoder's
/// prefill on the first call, and on each later call the verification pass
/// the decoder ran over its last proposal and the rewind that followed
/// (both known from the proposal and the new context). It then draws d_i
/// from row i - 1 of a pass over [x[N-1], d_1 .. d_{i-1}, padding], which has
/// as many tokens as the verification pass will, max_tokens + 1.
class PerfectDraft : public DraftSource {
 public:
  PerfectDraft(Model& copy, const SamplingParams& params) : model_(copy), sampler_(params) {}

  std::int64_t vocab_size() const override { return model_.config().vocab_size; }

  void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
               DraftProposal& out) override {
    const std::int64_t vocab = model_.config().vocab_size;
    const auto n = static_cast<std::int64_t>(context.size());
    if (last_verify_.empty()) {
      model_.reset();
      if (n > 1) model_.forward(context.first(static_cast<std::size_t>(n - 1)), 0);
    } else {
      model_.forward_all(last_verify_, last_n_ - 1);
      std::int64_t accepted = 0;
      while (accepted + 1 < static_cast<std::int64_t>(last_verify_.size()) &&
             last_n_ + accepted < n &&
             context[static_cast<std::size_t>(last_n_ + accepted)] ==
                 last_verify_[static_cast<std::size_t>(accepted + 1)]) {
        ++accepted;
      }
      model_.kv_cache().set_seq_len(last_n_ + accepted);
    }
    REQUIRE(model_.kv_cache().seq_len() == n - 1);

    out.tokens.clear();
    out.probs.assign(static_cast<std::size_t>(max_tokens * vocab), 0.0f);
    out.forward_passes = 0;
    std::vector<std::int32_t> pass(static_cast<std::size_t>(max_tokens + 1), 0);
    pass[0] = context.back();
    std::vector<std::int32_t> history(context.begin(), context.end());
    for (std::int64_t i = 0; i < max_tokens; ++i) {
      const std::span<const float> rows = model_.forward_all(pass, n - 1);
      ++out.forward_passes;
      const std::span<float> q = std::span(out.probs).subspan(
          static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab));
      sampler_.distribution(
          rows.subspan(static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab)),
          history, q);
      const std::int32_t d = sampler_.sample_from(q);
      out.tokens.push_back(d);
      history.push_back(d);
      pass[static_cast<std::size_t>(i + 1)] = d;
      model_.kv_cache().set_seq_len(n - 1);
    }
    last_verify_ = pass;  // [x[N-1], d_1 .. d_k]: the decoder's verification tokens
    last_n_ = n;
  }

  void reset() override {
    last_verify_.clear();
    sampler_.reset();
  }

 private:
  Model& model_;
  Sampler sampler_;
  std::vector<std::int32_t> last_verify_;
  std::int64_t last_n_ = 0;
};

}  // namespace

TEST_CASE("sampling: a drafter whose q is the target's p, bit for bit, is never rejected") {
  // p == q end to end: whatever the filters and the penalty, every draft is
  // accepted and every step emits k + 1 ids. A decoder that tested a draft
  // against the wrong row, or with the wrong history (the penalty makes
  // each row's p depend on the drafts before it), would reject some.
  ModelConfig cfg = tiny_config();
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 60);
  constexpr std::int64_t kTokens = 40;
  const SamplingParams settings[] = {sampling(1.0f),
                                     sampling(0.7f, 5),
                                     sampling(1.3f, 0, 0.8f),
                                     sampling(1.0f, 0, 1.0f, 1.5f),
                                     sampling(0.9f, 12, 0.9f, 1.2f, 77)};
  for (const SamplingParams& params : settings) {
    for (const std::int64_t k : {1, 3, 8}) {
      for (const std::vector<std::int32_t>& prompt :
           {random_ids(5, 40, 62), std::vector<std::int32_t>{3}}) {
        const std::string label = params.to_string() + ", k = " + std::to_string(k) +
                                  ", prompt of " + std::to_string(prompt.size());
        CAPTURE(label);
        Model target(cfg, w, 64);
        Model copy(cfg, w, 64);
        SamplingParams draft_params = params;
        draft_params.seed = splitmix64(params.seed);
        PerfectDraft draft(copy, draft_params);
        SpeculativeDecoder decoder(target, draft, params, SpeculativeParams{k});
        const SpeculativeGeneration gen = decoder.generate(prompt, kTokens, -1);
        const SpeculativeStats& st = decoder.stats();
        CHECK(static_cast<std::int64_t>(gen.ids.size()) == kTokens);
        CHECK(st.proposed > 0);
        CHECK(st.accepted == st.proposed);
        CHECK(st.steps == (kTokens + k) / (k + 1));
      }
    }
  }
}

TEST_CASE("verify_draft_token: p == q is accepted every time, with one uniform per test") {
  // p and q equal bit for bit: u * q(d) < p(d) = q(d) for every u < 1, so
  // every draft is accepted, as itself, and only the acceptance test's
  // uniform is drawn: max(p - q, 0), which has no mass at all, is never
  // drawn from. p as Sampler::distribution writes it for several filters
  // (zeros outside the kept set), one-hot, and with denormal entries.
  constexpr std::int64_t kV = 24;
  std::vector<std::vector<float>> ps;
  const Tensor t = random_tensor({kV}, 120);
  const std::vector<float> logits(t.f32(), t.f32() + kV);
  for (const SamplingParams& params :
       {sampling(1.0f), sampling(0.3f), sampling(2.0f, 5), sampling(1.0f, 0, 0.5f)}) {
    std::vector<float> p(kV);
    Sampler(params).distribution(logits, {}, p);
    ps.push_back(p);
  }
  ps.push_back(one_hot(kV, 7));
  std::vector<float> tiny = random_distribution(kV, 121);
  tiny[3] = std::numeric_limits<float>::denorm_min();
  tiny[4] = 5 * std::numeric_limits<float>::denorm_min();
  ps.push_back(tiny);

  Sampler decoder(sampling(1.0f, 0, 1.0f, 1.0f, 21));
  Sampler shadow(sampling(1.0f, 0, 1.0f, 1.0f, 21));
  std::vector<float> residual(kV);
  for (std::size_t c = 0; c < ps.size(); ++c) {
    const std::vector<float>& p = ps[c];
    for (std::int32_t d = 0; d < kV; ++d) {
      if (!(p[static_cast<std::size_t>(d)] > 0.0f)) continue;
      for (int rep = 0; rep < 50; ++rep) {
        const TokenVerdict v = verify_draft_token(p, p, d, decoder, residual);
        CHECK_MESSAGE(v.accepted, "case " << c << ", d = " << d);
        CHECK(v.token == d);
        shadow.uniform();
      }
    }
    // One-hot p is also what an empty q means: the same, for its one id.
    if (c == 4) {
      for (int rep = 0; rep < 50; ++rep) {
        CHECK(verify_draft_token(p, {}, 7, decoder, residual).accepted);
        shadow.uniform();
      }
    }
  }
  // Exactly one RNG output per call: the streams are still in step.
  CHECK(decoder.uniform() == shadow.uniform());
}

TEST_CASE("verify_draft_token: p and q equal but for a rounding at d fall back to p") {
  // Two distributions equal to float precision, except that p(d) is a few
  // denormals below q(d): p <= q everywhere, so max(p - q, 0) has no mass,
  // the case speculative.h documents as possible only through rounding.
  // The test u * q(d) < p(d) is exact in double, so d is accepted at exactly
  // p(d) / q(d) = 3/4, and a rejection's replacement is drawn from p.
  constexpr std::int64_t kV = 8;
  const std::int32_t d = 5;
  const float denorm = std::numeric_limits<float>::denorm_min();
  std::vector<float> q = random_distribution(kV, 31);
  q[d] = 4 * denorm;
  std::vector<float> p = q;
  p[d] = 3 * denorm;
  for (std::size_t i = 0; i < p.size(); ++i) REQUIRE(p[i] <= q[i]);

  Sampler decoder(sampling(1.0f, 0, 1.0f, 1.0f, 33));
  std::vector<float> residual(kV, -1.0f);
  std::vector<std::int64_t> replacements(kV, 0);
  std::int64_t accepted = 0;
  constexpr std::int64_t kTrials = 40000;
  for (std::int64_t i = 0; i < kTrials; ++i) {
    const TokenVerdict v = verify_draft_token(p, q, d, decoder, residual);
    if (v.accepted) {
      CHECK(v.token == d);
      ++accepted;
      continue;
    }
    ++replacements[static_cast<std::size_t>(v.token)];
    for (const float r : residual) CHECK(r == 0.0f);
  }
  check_rate(accepted, kTrials, 0.75, "acceptance of d at p(d) / q(d)");
  check_fits(replacements, as_double(p), "replacements against p");
  // Power: they are not uniform.
  check_rejects(replacements, std::vector<double>(kV, 1.0), "replacements against uniform");
}

// ===========================================================================
// SmolLM2-135M: greedy speculative decoding against plain greedy and torch
// ===========================================================================

namespace {

const char* const kModel = "SmolLM2-135M";
/// New tokens per generation: half the oracle's 64, enough for every k to
/// run several steps, rejections included; 16 under a sanitizer.
constexpr std::int64_t kSpecTokens = kSanitized ? 16 : 32;
/// Room for the longest prompt (15 tokens) twice, plus the generation.
constexpr std::int64_t kSmolMaxSeq = 64;

/// Records a skip, naming the files, if the checkpoint is not there.
bool skip_without_checkpoint() {
  std::string missing;
  for (const char* name : {"config.json", "model.safetensors"}) {
    const fs::path file = models_dir() / kModel / name;
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) {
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

const ModelConfig& smollm2_config() {
  static const ModelConfig cfg = ModelConfig::from_json_file(models_dir() / kModel / "config.json");
  return cfg;
}

/// Loaded once per process and shared by handle.
const Weights& smollm2_weights() {
  static const Weights weights = load_checkpoint(models_dir() / kModel);
  return weights;
}

/// The Q8_0 copy the draft model runs on, quantized once per process.
const Weights& smollm2_q8_0_weights() {
  static const Weights weights = [] {
    Weights w = smollm2_weights();
    quantize_weights_q8_0(w, smollm2_config());
    return w;
  }();
  return weights;
}

std::string prompt_file(int p, const std::string& what) {
  return "model/p" + std::to_string(p) + "_" + what + ".npy";
}

/// The oracle prompts to run, or under a sanitizer just `sanitized`.
std::vector<int> prompts_to_check(int sanitized) {
  if (kSanitized) return {sanitized};
  return {0, 1, 2};
}

std::vector<std::int64_t> ks_to_check() {
  if (kSanitized) return {1, 4};
  return {1, 2, 4, 8};
}

/// Plain greedy ids for `prompt`, computed once per process: both drafters'
/// cases compare against them.
const std::vector<std::int32_t>& plain_greedy_ids(Model& plain,
                                                  const std::vector<std::int32_t>& prompt) {
  static std::vector<std::pair<std::vector<std::int32_t>, std::vector<std::int32_t>>> cache;
  for (const auto& [key, ids] : cache) {
    if (key == prompt) return ids;
  }
  cache.emplace_back(prompt, plain_greedy(plain, prompt, kSpecTokens));
  return cache.back().second;
}

/// Two kernel threads for the duration of a case; see the file comment.
class TwoThreads {
 public:
  TwoThreads() { set_num_threads(2); }
  ~TwoThreads() { set_num_threads(0); }
  TwoThreads(const TwoThreads&) = delete;
  TwoThreads& operator=(const TwoThreads&) = delete;
};

/// Where `got` first leaves `expected`, the target's two best logits there
/// and their margin, from plain one-token passes: a margin near 1e-4 is a
/// forward_all reassociation tie (design §2.3), anything larger a bug.
std::string divergence(Model& model, std::span<const std::int32_t> prompt,
                       std::span<const std::int32_t> expected,
                       std::span<const std::int32_t> got) {
  std::size_t at = 0;
  while (at < expected.size() && at < got.size() && expected[at] == got[at]) ++at;
  if (at == expected.size() && at == got.size()) return "no divergence";
  std::vector<std::int32_t> context(prompt.begin(), prompt.end());
  context.insert(context.end(), expected.begin(),
                 expected.begin() + static_cast<std::ptrdiff_t>(at));
  model.reset();
  const std::span<const float> logits = model.forward(context, 0);
  std::vector<float> sorted(logits.begin(), logits.end());
  std::partial_sort(sorted.begin(), sorted.begin() + 2, sorted.end(), std::greater<>());
  return "first divergence at generated token " + std::to_string(at) + ": expected " +
         (at < expected.size() ? std::to_string(expected[at]) : "the end") + ", got " +
         (at < got.size() ? std::to_string(got[at]) : "the end") + "; top-2 logits " +
         std::to_string(sorted[0]) + " and " + std::to_string(sorted[1]) + ", margin " +
         std::to_string(sorted[0] - sorted[1]);
}

/// Greedy speculative generation with `drafter` against plain greedy
/// decoding and, when given, the oracle's greedy ids, for every k.
void check_greedy(Model& target, Model& plain, DraftSource& drafter, const char* drafter_name,
                  const std::vector<std::int32_t>& prompt, std::span<const std::int32_t> oracle,
                  const std::string& prompt_name) {
  const std::vector<std::int32_t>& expected = plain_greedy_ids(plain, prompt);
  if (!oracle.empty()) assert_equal(expected, oracle, prompt_name + ": plain greedy vs torch");
  for (const std::int64_t k : ks_to_check()) {
    const std::string label =
        prompt_name + ", " + drafter_name + ", k = " + std::to_string(k);
    SpeculativeDecoder decoder(target, drafter, SamplingParams{}, SpeculativeParams{k});
    const SpeculativeGeneration gen = decoder.generate(prompt, kSpecTokens, -1);
    if (gen.ids != expected) MESSAGE(label << ": " << divergence(plain, prompt, expected, gen.ids));
    assert_equal(gen.ids, expected, label + ": speculative vs plain greedy");
    if (!oracle.empty()) assert_equal(gen.ids, oracle, label + ": speculative vs torch");
    const SpeculativeStats& st = decoder.stats();
    check_stats_consistent(st, 1, kSpecTokens);
    MESSAGE(label << ": acceptance " << st.acceptance_rate() << ", " << st.tokens_per_step()
                  << " tokens per target pass (" << st.steps << " steps, " << st.draft_passes
                  << " draft passes)");
  }
}

}  // namespace

TEST_CASE("SmolLM2: greedy with a Q8_0 draft equals plain greedy and torch, k in {1, 2, 4, 8}") {
  if (skip_without_checkpoint()) return;
  const TwoThreads threads;
  Model target(smollm2_config(), smollm2_weights(), kSmolMaxSeq);
  Model plain(smollm2_config(), smollm2_weights(), kSmolMaxSeq);
  Model q8_0(smollm2_config(), smollm2_q8_0_weights(), kSmolMaxSeq);
  // p2: the prompt on which the Q8_0 draft is sometimes rejected.
  for (const int p : prompts_to_check(2)) {
    MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(p, "input_ids"), prompt_file(p, "greedy_ids")});
    const std::vector<std::int32_t> prompt =
        oracle_npy(prompt_file(p, "input_ids")).as_i32_narrowing();
    std::vector<std::int32_t> oracle =
        oracle_npy(prompt_file(p, "greedy_ids")).as_i32_narrowing();
    oracle.resize(static_cast<std::size_t>(kSpecTokens));
    DraftModel draft(q8_0, SamplingParams{});
    check_greedy(target, plain, draft, "Q8_0 draft", prompt, oracle, "p" + std::to_string(p));
  }
}

TEST_CASE("SmolLM2: greedy with n-gram drafts equals plain greedy and torch, k in {1, 2, 4, 8}") {
  if (skip_without_checkpoint()) return;
  const TwoThreads threads;
  Model target(smollm2_config(), smollm2_weights(), kSmolMaxSeq);
  Model plain(smollm2_config(), smollm2_weights(), kSmolMaxSeq);
  // p0: the prompt with the most n-gram hits.
  for (const int p : prompts_to_check(0)) {
    MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(p, "input_ids"), prompt_file(p, "greedy_ids")});
    const std::vector<std::int32_t> prompt =
        oracle_npy(prompt_file(p, "input_ids")).as_i32_narrowing();
    std::vector<std::int32_t> oracle =
        oracle_npy(prompt_file(p, "greedy_ids")).as_i32_narrowing();
    oracle.resize(static_cast<std::size_t>(kSpecTokens));
    NgramDraft ngram;
    check_greedy(target, plain, ngram, "n-gram", prompt, oracle, "p" + std::to_string(p));
    // A prompt that repeats itself, so that the n-gram drafter has
    // something to copy; against plain greedy only. p0's is the one it
    // copies most from.
    if (p != 0 || kSanitized) continue;
    std::vector<std::int32_t> twice = prompt;
    twice.insert(twice.end(), prompt.begin(), prompt.end());
    check_greedy(target, plain, ngram, "n-gram", twice, {}, "p" + std::to_string(p) + " twice");
  }
}

TEST_CASE("SmolLM2: always-right and always-wrong drafters leave the greedy ids unchanged") {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(2, "input_ids"), prompt_file(2, "greedy_ids")});
  const TwoThreads threads;
  Model target(smollm2_config(), smollm2_weights(), kSmolMaxSeq);
  const std::vector<std::int32_t> prompt =
      oracle_npy(prompt_file(2, "input_ids")).as_i32_narrowing();
  std::vector<std::int32_t> oracle = oracle_npy(prompt_file(2, "greedy_ids")).as_i32_narrowing();
  oracle.resize(static_cast<std::size_t>(kSpecTokens));
  std::vector<std::int32_t> script = prompt;
  script.insert(script.end(), oracle.begin(), oracle.end());
  const std::int64_t vocab = smollm2_config().vocab_size;

  for (const std::int64_t k : {kSanitized ? std::int64_t{4} : std::int64_t{8}}) {
    ScriptedDraft right(script, vocab, ScriptedDraft::Mode::kRight);
    SpeculativeDecoder fast(target, right, SamplingParams{}, SpeculativeParams{k});
    assert_equal(fast.generate(prompt, kSpecTokens, -1).ids, oracle, "always right");
    CHECK(fast.stats().accepted == fast.stats().proposed);
    CHECK(fast.stats().steps == (kSpecTokens + k) / (k + 1));

    ScriptedDraft wrong(script, vocab, ScriptedDraft::Mode::kWrong);
    SpeculativeDecoder slow(target, wrong, SamplingParams{}, SpeculativeParams{k});
    assert_equal(slow.generate(prompt, kSpecTokens, -1).ids, oracle, "always wrong");
    CHECK(slow.stats().accepted == 0);
    CHECK(slow.stats().steps == kSpecTokens);
  }
}

// ===========================================================================
// The fast paths: draw for draw against the code before them
// ===========================================================================
//
// The decoder and DraftModel make fused sampler calls
// (src/sampling/sampler_detail.h), and verify_draft_token() sums the
// residual as it writes it. None of that may move a draw. Each is held here
// to a copy of the code before it, run on the legacy sampler
// (common/legacy_sampler.h) from the same seeds: the same verdicts,
// residuals and exceptions; the same proposals, q rows bit for bit; the same
// generated ids, eos stops and acceptance counts.

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

bool bits_equal(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

/// Counts disagreements and keeps the first.
struct Disagreements {
  std::int64_t count = 0;
  std::int64_t checked = 0;
  std::string first;

  void check(bool same, const std::string& what) {
    ++checked;
    if (!same && count++ == 0) first = what;
  }
};

/// DraftModel::propose as it was at 19c2c22, on the legacy sampler. Its
/// argument checks are left out: the cases below give it valid contexts.
class LegacyDraftModel : public DraftSource {
 public:
  LegacyDraftModel(Model& model, const SamplingParams& sampling)
      : model_(&model), sampler_(seeded(sampling)) {}

  std::int64_t vocab_size() const override { return model_->config().vocab_size; }

  void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
               DraftProposal& out) override {
    Model& model = *model_;
    const std::int64_t vocab = model.config().vocab_size;
    const auto n = static_cast<std::int64_t>(context.size());
    const std::int64_t capacity = model.kv_cache().max_seq_len();
    const std::int64_t k = std::min(max_tokens, capacity - n + 1);
    const std::int64_t held =
        std::min(static_cast<std::int64_t>(cached_.size()), model.kv_cache().seq_len());
    std::int64_t lcp = 0;
    while (lcp < held && lcp < n - 1 &&
           cached_[static_cast<std::size_t>(lcp)] == context[static_cast<std::size_t>(lcp)]) {
      ++lcp;
    }
    std::span<const float> logits =
        model.forward(context.subspan(static_cast<std::size_t>(lcp)), lcp);
    cached_.assign(context.begin(), context.end());
    std::int64_t passes = 1;

    const bool greedy = sampler_.params().temperature <= 0.0f;
    history_.assign(context.begin(), context.end());
    out.tokens.clear();
    out.probs.clear();
    if (!greedy) out.probs.resize(static_cast<std::size_t>(k * vocab));
    for (std::int64_t i = 0; i < k; ++i) {
      std::int32_t d = 0;
      if (greedy) {
        scratch_.assign(logits.begin(), logits.end());
        d = sampler_.sample(scratch_, history_);
      } else {
        const std::span<float> q = std::span(out.probs).subspan(
            static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab));
        sampler_.distribution(logits, history_, q);
        d = sampler_.sample_from(q);
      }
      out.tokens.push_back(d);
      history_.push_back(d);
      if (i + 1 == k) break;
      logits = model.forward(std::span(&d, 1), n + i);
      cached_.push_back(d);
      ++passes;
    }
    out.forward_passes = passes;
  }

  void reset() override {
    cached_.clear();
    model_->reset();
    sampler_.reset();
  }

 private:
  static SamplingParams seeded(SamplingParams p) {
    p.seed = splitmix64(p.seed);
    return p;
  }

  Model* model_;
  legacy::Sampler sampler_;
  std::vector<std::int32_t> cached_;
  std::vector<std::int32_t> history_;
  std::vector<float> scratch_;
};

struct LegacyGeneration {
  std::vector<std::int32_t> ids;
  bool stopped_at_eos = false;
  std::int64_t proposed = 0;
  std::int64_t accepted = 0;
};

/// SpeculativeDecoder::generate as it was at 19c2c22, on the legacy sampler
/// (which plays the decoder's RNG, and carries over from call to call as the
/// decoder's does). The argument checks are left out.
LegacyGeneration legacy_generate(Model& target, DraftSource& draft, legacy::Sampler& sampler,
                                 std::int64_t num_draft, std::span<const std::int32_t> prompt,
                                 std::int64_t max_tokens, std::int32_t eos_id) {
  const std::int64_t vocab = target.config().vocab_size;
  const std::int64_t capacity = target.kv_cache().max_seq_len();
  const auto n_prompt = static_cast<std::int64_t>(prompt.size());
  const bool greedy = sampler.params().temperature <= 0.0f;

  LegacyGeneration gen;
  if (max_tokens == 0) return gen;
  std::vector<std::int32_t> context(prompt.begin(), prompt.end());
  target.reset();
  if (n_prompt > 1) target.forward(prompt.first(static_cast<std::size_t>(n_prompt - 1)), 0);
  std::vector<float> p(static_cast<std::size_t>(vocab));
  std::vector<float> residual(static_cast<std::size_t>(vocab));
  std::vector<float> scratch;

  const auto choose = [&](std::span<const float> row, std::span<const std::int32_t> history) {
    if (greedy) {
      scratch.assign(row.begin(), row.end());
      return sampler.sample(scratch, history);
    }
    sampler.distribution(row, history, p);
    return sampler.sample_from(p);
  };
  const auto verify = [&](std::span<const float> row, std::span<const float> q, std::int32_t d,
                          std::span<const std::int32_t> history) {
    if (greedy) {
      const std::int32_t best = choose(row, history);
      return std::pair<bool, std::int32_t>{best == d, best};
    }
    sampler.distribution(row, history, p);
    return legacy::verify_draft_token(p, q, d, sampler, residual);
  };

  bool done = false;
  const auto emit = [&](std::int32_t id) {
    if (id == eos_id) {
      gen.stopped_at_eos = true;
      done = true;
      return;
    }
    gen.ids.push_back(id);
    context.push_back(id);
    done = static_cast<std::int64_t>(gen.ids.size()) == max_tokens;
  };

  DraftProposal proposal;
  std::vector<std::int32_t> verify_tokens;
  while (!done) {
    const auto n = static_cast<std::int64_t>(context.size());
    const std::int64_t wanted = max_tokens - static_cast<std::int64_t>(gen.ids.size());
    const std::int64_t asked = std::min({num_draft, wanted - 1, capacity - n});
    proposal.tokens.clear();
    proposal.probs.clear();
    proposal.forward_passes = 0;
    if (asked > 0) draft.propose(context, asked, proposal);
    const auto k = static_cast<std::int64_t>(proposal.tokens.size());

    verify_tokens.assign(1, context.back());
    verify_tokens.insert(verify_tokens.end(), proposal.tokens.begin(), proposal.tokens.end());
    const std::span<const float> rows = target.forward_all(verify_tokens, n - 1);
    gen.proposed += k;

    std::int64_t accepted = 0;
    std::int32_t own = -1;
    const auto row = [&](std::int64_t i) {
      return rows.subspan(static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab));
    };
    for (std::int64_t i = 0; i < k && !done; ++i) {
      const std::span<const float> q =
          proposal.probs.empty()
              ? std::span<const float>()
              : std::span<const float>(proposal.probs)
                    .subspan(static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab));
      const auto [ok, token] = verify(row(i), q, proposal.tokens[static_cast<std::size_t>(i)],
                                      context);
      if (!ok) {
        own = token;
        break;
      }
      ++accepted;
      emit(token);
    }
    if (!done && accepted == k) own = choose(row(k), context);
    gen.accepted += accepted;
    target.kv_cache().set_seq_len(n + accepted);
    if (!done) emit(own);
  }
  return gen;
}

/// The params the decoder and drafter cases run: every sampling stage alone
/// and together, and greedy with and without a penalty.
std::vector<SamplingParams> fast_path_sampling(std::uint64_t seed) {
  return {sampling(1.0f, 0, 1.0f, 1.0f, seed),       // plain
          sampling(0.7f, 5, 1.0f, 1.0f, seed + 1),   // top-k
          sampling(1.2f, 0, 0.8f, 1.0f, seed + 2),   // top-p
          sampling(0.9f, 0, 1.0f, 1.3f, seed + 3),   // a penalty
          sampling(0.8f, 20, 0.9f, 1.2f, seed + 4),  // everything
          sampling(0.0f, 0, 1.0f, 1.0f, seed + 5),   // greedy
          sampling(0.0f, 0, 1.0f, 1.4f, seed + 6)};  // greedy with a penalty
}

/// "accepted d", "rejected, t", or the invalid_argument's message.
template <class F>
std::string outcome(F&& verify) {
  try {
    const auto [accepted, token] = verify();
    return (accepted ? "accepted " : "rejected, ") + std::to_string(token);
  } catch (const std::invalid_argument& e) {
    return std::string("invalid_argument: ") + e.what();
  }
}

}  // namespace

TEST_CASE("fast paths: verify_draft_token decides what it decided, residual and errors included") {
  Disagreements m;
  std::uint64_t seed = 7000;
  const auto compare = [&](std::span<const float> p, std::span<const float> q, std::int32_t d,
                           const std::string& label) {
    const SamplingParams params = sampling(1.0f, 0, 1.0f, 1.0f, seed++);
    Sampler now(params);
    legacy::Sampler then(params);
    std::vector<float> r_now(p.size(), -1.0f);
    std::vector<float> r_then(p.size(), -1.0f);
    const std::string a = outcome([&] {
      const TokenVerdict v = verify_draft_token(p, q, d, now, r_now);
      return std::pair<bool, std::int32_t>{v.accepted, v.token};
    });
    const std::string b =
        outcome([&] { return legacy::verify_draft_token(p, q, d, then, r_then); });
    m.check(a == b, label + ": '" + a + "' vs '" + b + "'");
    m.check(bits_equal(r_now, r_then), label + ": residual");
    m.check(now.uniform() == then.uniform(), label + ": the RNGs drifted apart");
  };

  for (const std::int64_t n : {1, 2, 8, 63, 64, 65, 300, 4097}) {
    const auto size = static_cast<std::size_t>(n);
    std::set<std::int32_t> third;
    std::set<std::int32_t> rest;
    for (std::int32_t i = 0; i < static_cast<std::int32_t>(n); ++i) {
      (i % 3 == 0 ? third : rest).insert(i);
    }
    // p: smooth, peaked, and on a third of the ids.
    const std::vector<std::vector<float>> ps{
        random_distribution(n, seed++), random_distribution(n, seed++, 4.0f),
        restricted(random_distribution(n, seed++), third)};
    for (std::size_t pi = 0; pi < ps.size(); ++pi) {
      const std::vector<float>& p = ps[pi];
      // q: one-hot, another distribution, close to p, on the ids p's third
      // leaves out, p itself, and p with one id's mass moved elsewhere.
      std::vector<std::pair<std::string, std::vector<float>>> qs;
      qs.emplace_back("one-hot", std::vector<float>{});
      qs.emplace_back("other", random_distribution(n, seed++));
      std::vector<float> close = p;
      for (std::size_t j = 0; j < size; ++j) {
        close[j] *= 1.0f + 1e-3f * static_cast<float>(static_cast<int>(j % 3) - 1);
      }
      qs.emplace_back("close", close);
      if (!rest.empty()) {
        qs.emplace_back("disjoint", restricted(random_distribution(n, seed++), rest));
      }
      qs.emplace_back("p itself", p);
      for (const auto& [kind, q] : qs) {
        const std::size_t step = std::max<std::size_t>(1, size / 5);
        for (std::size_t at = 0; at < size; at += step) {
          if (!q.empty() && !(q[at] > 0.0f)) continue;
          for (int s = 0; s < 6; ++s) {
            compare(p, q, static_cast<std::int32_t>(at),
                    "n = " + std::to_string(n) + ", p " + std::to_string(pi) + ", q " + kind +
                        ", d = " + std::to_string(at));
          }
        }
      }
    }

    // What a caller should never pass, compared all the same: a draft q
    // calls impossible, a NaN or negative q elsewhere (the residual then has
    // a NaN, or mass where p has none), a q(d) of +inf, a NaN in p, and
    // spans of the wrong sizes.
    const std::vector<float>& p = ps[0];
    std::vector<float> q = random_distribution(n, seed++);
    const auto d = static_cast<std::int32_t>(size / 2);
    const auto other = static_cast<std::size_t>((size / 2 + 1) % size);
    const std::string label = "n = " + std::to_string(n) + ", bad input";
    std::vector<float> impossible = q;
    impossible[static_cast<std::size_t>(d)] = 0.0f;
    compare(p, impossible, d, label + ": q(d) = 0");
    impossible[static_cast<std::size_t>(d)] = kNaN;
    compare(p, impossible, d, label + ": q(d) NaN");
    impossible[static_cast<std::size_t>(d)] = kInf;
    compare(p, impossible, d, label + ": q(d) = inf");
    if (other != static_cast<std::size_t>(d)) {
      for (const float bad : {kNaN, -0.25f, -kInf}) {
        std::vector<float> broken = q;
        broken[other] = bad;
        for (int s = 0; s < 6; ++s) compare(p, broken, d, label + ": q elsewhere");
      }
    }
    std::vector<float> nan_p = p;
    nan_p[other] = kNaN;
    for (int s = 0; s < 6; ++s) compare(nan_p, q, d, label + ": NaN in p");
    for (int s = 0; s < 6; ++s) compare(nan_p, {}, d, label + ": NaN in p, one-hot");
    compare(p, std::vector<float>(size + 1, 0.1f), d, label + ": q too long");
    compare(p, q, static_cast<std::int32_t>(n), label + ": d out of range");
    compare(p, q, -1, label + ": d < 0");
    compare({}, {}, 0, label + ": p empty");
    std::vector<float> short_residual(size + 2);
    Sampler now(sampling(1.0f));
    legacy::Sampler then(sampling(1.0f));
    std::vector<float> short_then(size + 2);
    m.check(outcome([&] {
              const TokenVerdict v = verify_draft_token(p, q, d, now, short_residual);
              return std::pair<bool, std::int32_t>{v.accepted, v.token};
            }) == outcome([&] { return legacy::verify_draft_token(p, q, d, then, short_then); }),
            label + ": residual of the wrong size");
  }
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " disagreements, first: " << m.first);
}

TEST_CASE("fast paths: DraftModel proposes what it proposed, q rows bit for bit") {
  // A 300-id vocabulary, so that a draw's walk has blocks (detail::Walk),
  // and contexts that grow, take part of each proposal, and rewind.
  ModelConfig cfg = tiny_config();
  cfg.vocab_size = 300;
  cfg.max_position_embeddings = 64;
  const Weights w = spread_weights(cfg, 80);
  Disagreements m;
  std::uint64_t seed = 81;
  for (const SamplingParams& base : fast_path_sampling(0)) {
    for (int run = 0; run < 3; ++run) {
      SamplingParams params = base;
      params.seed = seed++;
      const std::string label = params.to_string();
      Model model_now(cfg, w, 40);
      Model model_then(cfg, w, 40);
      DraftModel now(model_now, params);
      LegacyDraftModel then(model_then, params);
      std::vector<std::int32_t> context = random_ids(5, 300, seed++);
      const std::vector<std::int32_t> extra = random_ids(32, 300, seed++);
      for (std::size_t step = 0; step < 10 && context.size() + 6 <= 40; ++step) {
        if (step == 6) {
          // A full reset, as SpeculativeDecoder::reset() makes it.
          now.reset();
          then.reset();
        }
        const auto k = static_cast<std::int64_t>(1 + step % 4);
        DraftProposal x;
        DraftProposal y;
        now.propose(context, k, x);
        then.propose(context, k, y);
        const std::string at = label + ", step " + std::to_string(step);
        m.check(x.tokens == y.tokens, at + ": tokens");
        m.check(bits_equal(x.probs, y.probs), at + ": probs");
        m.check(x.forward_passes == y.forward_passes, at + ": passes");
        // Accept part of the proposal, add the target's own token, and now
        // and then roll back further.
        const std::size_t take = std::min(x.tokens.size(), step % 3);
        context.insert(context.end(), x.tokens.begin(),
                       x.tokens.begin() + static_cast<std::ptrdiff_t>(take));
        context.push_back(extra[step]);
        if (step == 4) context.resize(context.size() - 3);
      }
    }
  }
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " disagreements, first: " << m.first);
}

TEST_CASE("fast paths: the decoder generates what it generated, id for id, every drafter") {
  // Seven sampling setups (every stage, greedy with and without a penalty),
  // four drafters (a sampling draft model with params of its own, one with
  // the decoder's params as the CLI makes it, a greedy one, n-grams), k = 1
  // and 3, eos stops or not, an 8-id vocabulary, where draws hit every id,
  // and a 300-id one, where walks have blocks. Each decoder runs several
  // generations, its RNG carrying over, against the legacy decoder on the
  // legacy sampler.
  Disagreements m;
  std::uint64_t seed = 300;
  for (const std::int64_t vocab : {std::int64_t{8}, std::int64_t{300}}) {
    ModelConfig cfg = tiny_config();
    cfg.vocab_size = vocab;
    cfg.max_position_embeddings = 64;
    const Weights target_weights = spread_weights(cfg, 90);
    const Weights draft_weights = spread_weights(cfg, 91);
    const auto v = static_cast<std::int32_t>(vocab);
    for (const SamplingParams& params : fast_path_sampling(seed)) {
      seed += 10;
      for (const char* drafter : {"draft model", "draft model, same params", "greedy draft model",
                                  "n-gram"}) {
        for (const std::int64_t k : {std::int64_t{1}, std::int64_t{3}}) {
          const std::string label = "vocab " + std::to_string(vocab) + ", " +
                                    params.to_string() + ", " + drafter + ", k = " +
                                    std::to_string(k);
          Model target_now(cfg, target_weights, 48);
          Model target_then(cfg, target_weights, 48);
          Model draft_now_model(cfg, draft_weights, 48);
          Model draft_then_model(cfg, draft_weights, 48);
          const std::string kind = drafter;
          const SamplingParams draft_params = kind == "draft model"
                                                  ? sampling(1.1f, 0, 1.0f, 1.0f, seed + 1)
                                              : kind == "greedy draft model" ? SamplingParams{}
                                                                             : params;
          DraftModel model_now(draft_now_model, draft_params);
          LegacyDraftModel model_then(draft_then_model, draft_params);
          NgramDraft ngram_now(3, 1);
          NgramDraft ngram_then(3, 1);
          DraftSource& now_draft =
              kind == "n-gram" ? static_cast<DraftSource&>(ngram_now) : model_now;
          DraftSource& then_draft =
              kind == "n-gram" ? static_cast<DraftSource&>(ngram_then) : model_then;

          SpeculativeDecoder decoder(target_now, now_draft, params, SpeculativeParams{k});
          legacy::Sampler legacy_rng(params);
          for (int run = 0; run < 5; ++run) {
            // A prompt that repeats itself, so that n-grams propose too.
            std::vector<std::int32_t> prompt = random_ids(3 + static_cast<std::size_t>(run % 3), v,
                                                          seed + static_cast<std::uint64_t>(run));
            const std::vector<std::int32_t> head = prompt;
            prompt.insert(prompt.end(), head.begin(), head.end());
            const std::int32_t eos = run % 2 == 0 ? -1 : static_cast<std::int32_t>(run % v);
            const SpeculativeStats before = decoder.stats();
            const SpeculativeGeneration gen = decoder.generate(prompt, 16, eos);
            const LegacyGeneration ref =
                legacy_generate(target_then, then_draft, legacy_rng, k, prompt, 16, eos);
            const std::string at = label + ", run " + std::to_string(run);
            m.check(gen.ids == ref.ids, at + ": ids");
            m.check(gen.stopped_at_eos == ref.stopped_at_eos, at + ": eos");
            m.check(decoder.stats().proposed - before.proposed == ref.proposed, at + ": proposed");
            m.check(decoder.stats().accepted - before.accepted == ref.accepted, at + ": accepted");
          }
        }
      }
    }
  }
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " disagreements, first: " << m.first);
}
