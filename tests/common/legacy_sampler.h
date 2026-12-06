// The sampler as it was before its fast paths: the reference they are held
// to, draw for draw.
//
// A verbatim copy of src/sampling/sampler.cpp (Sampler, stages 1-5,
// distribution(), sample_from(), uniform()) and of verify_draft_token() from
// src/speculative/speculative_decoder.cpp, both at 19c2c22, before the
// sampling fast paths. Only the packaging differs: a header, a class of its
// own with the same members, verify_draft_token() returning a pair, and
// some comments shortened. DO NOT optimize or "fix" anything here: its whole
// value is that it is the old code. tests/sampling and tests/speculative
// check that the current code returns what this returns, from the same
// seeds, bit for bit, and throws what it throws.
//
// Header-only, like random.h, so that both suites can use it without a new
// source file.

#ifndef MINILLM_TESTS_COMMON_LEGACY_SAMPLER_H
#define MINILLM_TESTS_COMMON_LEGACY_SAMPLER_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <locale>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "minillm/sampler.h"

namespace minillm::test::legacy {

inline constexpr float kNegInf = -std::numeric_limits<float>::infinity();

/// Formats a float the way a person would write it (0.7, not 0.700000),
/// independent of the global locale.
inline std::string format_float(float v) {
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << v;
  return os.str();
}

/// (value descending, id ascending). A strict total order as long as no value
/// is NaN, so "the k largest" is a well-defined set even with ties.
struct Descending {
  const float* values;
  bool operator()(std::int32_t a, std::int32_t b) const {
    return values[a] > values[b] || (values[a] == values[b] && a < b);
  }
};

/// Same rule as ops::argmax, which is torch.argmax's: the first NaN if there
/// is one; otherwise strictly greater wins, so ties go to the lowest id.
inline std::int32_t argmax(std::span<const float> logits) {
  for (std::size_t i = 0; i < logits.size(); ++i) {
    if (std::isnan(logits[i])) return static_cast<std::int32_t>(i);
  }
  std::size_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[best]) best = i;
  }
  return static_cast<std::int32_t>(best);
}

/// The largest logit, or -inf if there is none. NaNs are skipped: std::max
/// keeps its first argument against one.
inline float largest(std::span<const float> logits) {
  float lanes[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
  std::size_t i = 0;
  for (; i + 4 <= logits.size(); i += 4) {
    for (std::size_t j = 0; j < 4; ++j) lanes[j] = std::max(lanes[j], logits[i + j]);
  }
  for (; i < logits.size(); ++i) lanes[0] = std::max(lanes[0], logits[i]);
  return std::max(std::max(lanes[0], lanes[1]), std::max(lanes[2], lanes[3]));
}

/// Stage 1. Each distinct id in `history` is penalized exactly once.
inline void apply_repetition_penalty(std::span<float> logits,
                                     std::span<const std::int32_t> history, float penalty,
                                     const char* fn) {
  std::vector<std::int32_t> ids(history.begin(), history.end());
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  if (ids.empty()) return;

  const auto vocab_size = static_cast<std::int64_t>(logits.size());
  for (const std::int32_t id : {ids.front(), ids.back()}) {
    if (id < 0 || id >= vocab_size) {
      throw std::out_of_range(std::string(fn) + ": history id " + std::to_string(id) +
                              " out of range for vocab size " + std::to_string(vocab_size));
    }
  }

  float* const x = logits.data();
  for (const std::int32_t id : ids) {
    x[id] = x[id] > 0.0f ? x[id] / penalty : x[id] * penalty;
  }
}

/// Stage 4. Shrinks `ids` to the shortest prefix, in descending weight order,
/// whose weight reaches `threshold`, and returns that prefix's weight.
inline double keep_nucleus(std::vector<std::int32_t>& ids, const float* weights,
                           double threshold, bool sorted) {
  const Descending order{weights};
  std::size_t ordered = sorted ? ids.size() : 0;  // ids[0, ordered) are final
  std::size_t chunk = 64;
  double kept = 0.0;
  std::size_t n_kept = 0;
  do {
    if (n_kept == ordered) {
      const auto first = ids.begin() + static_cast<std::ptrdiff_t>(ordered);
      ordered = std::min(ids.size(), ordered + chunk);
      const auto last = ids.begin() + static_cast<std::ptrdiff_t>(ordered);
      if (last != ids.end()) std::nth_element(first, last, ids.end(), order);
      std::sort(first, last, order);
      chunk *= 4;
    }
    kept += weights[ids[n_kept++]];
  } while (n_kept < ids.size() && kept < threshold);
  ids.resize(n_kept);
  return kept;
}

/// 53 random bits from one engine output, as a double in [0, 1).
inline double uniform01(std::mt19937_64& rng) {
  return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

struct Kept {
  std::int32_t only = -1;
  std::vector<std::int32_t> ids;
  double total = 0.0;
};

/// Stages 1-4, as one function: separate temperature and exp passes, an id
/// list for every row.
inline Kept keep(const SamplingParams& params, std::span<float> logits,
                 std::span<const std::int32_t> history, const char* fn) {
  if (logits.empty()) throw std::invalid_argument(std::string(fn) + ": logits is empty");
  if (logits.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument(std::string(fn) + ": " + std::to_string(logits.size()) +
                                " logits do not fit int32 token ids");
  }

  Kept kept;
  if (params.repetition_penalty != 1.0f) {
    apply_repetition_penalty(logits, history, params.repetition_penalty, fn);
  }
  if (params.temperature <= 0.0f) {
    kept.only = argmax(logits);
    return kept;
  }

  const float max_logit = largest(logits);
  if (std::isinf(max_logit)) {
    kept.only = max_logit < 0.0f
                    ? 0
                    : static_cast<std::int32_t>(std::find(logits.begin(), logits.end(), max_logit) -
                                                logits.begin());
    return kept;
  }

  const float temperature = params.top_k == 1 ? 1.0f : params.temperature;
  for (float& v : logits) {
    v = (v - max_logit) / temperature;
    if (std::isnan(v)) v = kNegInf;
  }

  float* const x = logits.data();
  const std::size_t n = logits.size();
  const std::size_t k = params.top_k > 0 && static_cast<std::uint64_t>(params.top_k) < n
                            ? static_cast<std::size_t>(params.top_k)
                            : n;
  const bool top_p = params.top_p < 1.0f;

  std::vector<std::int32_t>& ids = kept.ids;
  ids.resize(n);
  std::iota(ids.begin(), ids.end(), 0);

  if (k < n) {
    const Descending order{x};
    std::nth_element(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k), ids.end(), order);
    ids.resize(k);
    std::sort(ids.begin(), ids.end(), order);
  }

  double total = 0.0;
  for (const std::int32_t id : ids) {
    x[id] = std::exp(x[id]);
    total += x[id];
  }

  if (top_p) total = keep_nucleus(ids, x, static_cast<double>(params.top_p) * total, k < n);
  kept.total = total;
  return kept;
}

/// The old Sampler: the same params and engine, the old code.
class Sampler {
 public:
  explicit Sampler(const SamplingParams& params) : params_(params), rng_(params.seed) {
    params_.validate();
  }

  std::int32_t sample(std::span<float> logits, std::span<const std::int32_t> history) {
    const Kept kept = keep(params_, logits, history, "Sampler::sample");
    if (kept.only >= 0) return kept.only;

    const float* const x = logits.data();
    const double target = uniform01(rng_) * kept.total;
    double cumulative = 0.0;
    for (const std::int32_t id : kept.ids) {
      cumulative += x[id];
      if (target < cumulative) return id;
    }
    return kept.ids.back();
  }

  void distribution(std::span<const float> logits, std::span<const std::int32_t> history,
                    std::span<float> probs) const {
    if (logits.empty()) throw std::invalid_argument("Sampler::distribution: logits is empty");
    if (probs.size() != logits.size()) {
      throw std::invalid_argument("Sampler::distribution: probs has " +
                                  std::to_string(probs.size()) + " entries for " +
                                  std::to_string(logits.size()) + " logits");
    }

    if (probs.data() != logits.data()) std::copy(logits.begin(), logits.end(), probs.begin());
    const Kept kept = keep(params_, probs, history, "Sampler::distribution");
    if (kept.only >= 0) {
      std::fill(probs.begin(), probs.end(), 0.0f);
      probs[static_cast<std::size_t>(kept.only)] = 1.0f;
      return;
    }

    std::vector<float> weights(kept.ids.size());
    for (std::size_t j = 0; j < kept.ids.size(); ++j) {
      weights[j] = probs[static_cast<std::size_t>(kept.ids[j])];
    }
    std::fill(probs.begin(), probs.end(), 0.0f);
    for (std::size_t j = 0; j < kept.ids.size(); ++j) {
      probs[static_cast<std::size_t>(kept.ids[j])] =
          static_cast<float>(static_cast<double>(weights[j]) / kept.total);
    }
  }

  std::int32_t sample_from(std::span<const float> weights) {
    if (weights.empty()) throw std::invalid_argument("Sampler::sample_from: weights is empty");
    if (weights.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Sampler::sample_from: " + std::to_string(weights.size()) +
                                  " weights do not fit int32 token ids");
    }
    double total = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      if (!(weights[i] >= 0.0f) || std::isinf(weights[i])) {
        throw std::invalid_argument("Sampler::sample_from: weight " + std::to_string(i) + " is " +
                                    format_float(weights[i]) +
                                    ", but weights must be finite and >= 0");
      }
      total += weights[i];
    }
    if (!(total > 0.0)) throw std::invalid_argument("Sampler::sample_from: the weights sum to 0");

    const double target = uniform01(rng_) * total;
    double cumulative = 0.0;
    std::size_t last = 0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      if (weights[i] == 0.0f) continue;
      cumulative += weights[i];
      last = i;
      if (target < cumulative) return static_cast<std::int32_t>(i);
    }
    return static_cast<std::int32_t>(last);
  }

  double uniform() { return uniform01(rng_); }

  void reset() { rng_.seed(params_.seed); }

  const SamplingParams& params() const { return params_; }

 private:
  SamplingParams params_;
  std::mt19937_64 rng_;
};

/// verify_draft_token() as it was: (accepted, token).
inline std::pair<bool, std::int32_t> verify_draft_token(std::span<const float> p,
                                                        std::span<const float> q, std::int32_t d,
                                                        Sampler& sampler,
                                                        std::span<float> residual) {
  const auto fail = [](const std::string& message) {
    throw std::invalid_argument("verify_draft_token: " + message);
  };
  if (p.empty()) fail("p is empty");
  if (!q.empty() && q.size() != p.size()) {
    fail("q has " + std::to_string(q.size()) + " entries and p " + std::to_string(p.size()) +
         "; q must be p's size, or empty for a one-hot draft");
  }
  if (residual.size() != p.size()) {
    fail("residual has " + std::to_string(residual.size()) + " entries and p " +
         std::to_string(p.size()));
  }
  if (d < 0 || static_cast<std::size_t>(d) >= p.size()) {
    fail("draft token " + std::to_string(d) + " is outside [0, " + std::to_string(p.size()) + ")");
  }
  const auto at = static_cast<std::size_t>(d);
  const float q_d = q.empty() ? 1.0f : q[at];
  if (!(q_d > 0.0f)) {
    fail("q(" + std::to_string(d) + ") = " + std::to_string(q_d) +
         ", but the draft token must have been possible under q");
  }

  if (sampler.uniform() * static_cast<double>(q_d) < static_cast<double>(p[at])) {
    return {true, d};
  }

  bool any = false;
  for (std::size_t i = 0; i < p.size(); ++i) {
    const float q_i = q.empty() ? (i == at ? 1.0f : 0.0f) : q[i];
    residual[i] = std::max(p[i] - q_i, 0.0f);
    any = any || residual[i] > 0.0f;
  }
  return {false, sampler.sample_from(any ? std::span<const float>(residual) : p)};
}

}  // namespace minillm::test::legacy

#endif  // MINILLM_TESTS_COMMON_LEGACY_SAMPLER_H
