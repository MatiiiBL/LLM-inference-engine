// Sampler — owned by workflow 07-sampling.
//
// The stages run in the order sampler.h documents. Two things keep every draw
// reproducible across platforms and standard libraries:
//
//   * Candidates are ordered by (value descending, id ascending), a strict
//     total order, and always summed and walked in a canonical order — never
//     in whatever arrangement std::nth_element happened to leave behind,
//     which differs between libc++ and libstdc++.
//   * The draw maps raw std::mt19937_64 output (fully specified by the
//     standard) to [0, 1) by hand and walks the cumulative sum itself.
//     std::uniform_real_distribution and std::discrete_distribution are not
//     specified tightly enough to give the same answer everywhere.
//
// The only platform dependence left is std::exp's last ulp, which can move a
// draw only when it lands exactly on a probability boundary.
//
// distribution(), sample_from() and uniform() are the speculative decoder's
// view of the same stages (speculative-decoding workflow). Stages 1-4 live in
// one function, keep(), that sample() and distribution() both run, so the
// weights distribution() writes out are the very floats sample() walks, and
// their sum is the same double: one draws from exactly what the other
// reports.
//
// Without top-k and top-p, which is how sampling usually runs, every id is a
// candidate: keep() then makes no id list, divides by the temperature and
// takes the exp in one pass, and distribution() normalizes the weights where
// they are. A draw walks from the block its running sum ends in
// (detail::Walk) rather than from id 0. None of it changes a value or the
// order of a sum, so no draw changes: tests/sampling compares every path
// with a verbatim copy of the code before it (tests/common/legacy_sampler.h).
// sampler_detail.h has the fused calls the speculative decoder makes.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "minillm/sampler.h"
#include "sampler_detail.h"

namespace minillm {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

[[noreturn]] void fail(const std::string& message) {
  throw std::invalid_argument("SamplingParams: " + message);
}

/// Formats a float the way a person would write it (0.7, not 0.700000),
/// independent of the global locale.
std::string format_float(float v) {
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
std::int32_t argmax(std::span<const float> logits) {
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
/// keeps its first argument against one. Four running maxima rather than one
/// make the loop bound by throughput, not by one long chain of comparisons.
float largest(std::span<const float> logits) {
  float lanes[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
  std::size_t i = 0;
  for (; i + 4 <= logits.size(); i += 4) {
    for (std::size_t j = 0; j < 4; ++j) lanes[j] = std::max(lanes[j], logits[i + j]);
  }
  for (; i < logits.size(); ++i) lanes[0] = std::max(lanes[0], logits[i]);
  return std::max(std::max(lanes[0], lanes[1]), std::max(lanes[2], lanes[3]));
}

/// Stage 1. Each distinct id in `history` is penalized exactly once. `fn`
/// names the caller in the error message.
void apply_repetition_penalty(std::span<float> logits, std::span<const std::int32_t> history,
                              float penalty, const char* fn) {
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
    // Dividing a negative logit would make the token *more* likely.
    x[id] = x[id] > 0.0f ? x[id] / penalty : x[id] * penalty;
  }
}

/// Stage 4. Shrinks `ids` to the shortest prefix, in descending weight order,
/// whose weight reaches `threshold`, and returns that prefix's weight. The
/// first id is always kept.
///
/// Unless `ids` is already sorted, the order is established lazily, in
/// growing chunks: the nucleus is usually a sliver of the vocabulary, and
/// sorting all 49152 candidates would cost more than everything else in a
/// sample put together.
double keep_nucleus(std::vector<std::int32_t>& ids, const float* weights, double threshold,
                    bool sorted) {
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
double uniform01(std::mt19937_64& rng) {
  return static_cast<double>(rng() >> 11) * 0x1.0p-53;
}

/// The checks every entry point that runs the stages makes first. `fn`
/// names the caller in the messages.
void check_logits(std::span<const float> logits, const char* fn) {
  if (logits.empty()) throw std::invalid_argument(std::string(fn) + ": logits is empty");
  if (logits.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument(std::string(fn) + ": " + std::to_string(logits.size()) +
                                " logits do not fit int32 token ids");
  }
}

/// Stages 1-4 of sampler.h on `logits`, which they use as scratch: sample()
/// and distribution() both run exactly this, so the weights one draws from
/// are the weights the other writes out. `fn` names the caller in messages.
detail::Kept keep(const SamplingParams& params, std::span<float> logits,
                  std::span<const std::int32_t> history, const char* fn) {
  check_logits(logits, fn);

  detail::Kept kept;
  // 1. Repetition penalty — before the greedy short-circuit, so it applies there too.
  if (params.repetition_penalty != 1.0f) {
    apply_repetition_penalty(logits, history, params.repetition_penalty, fn);
  }
  if (params.temperature <= 0.0f) {
    kept.only = argmax(logits);
    return kept;
  }

  // Every logit -inf (or NaN), or some +inf: there is no proper
  // distribution, and the most likely token is the only sensible answer.
  const float max_logit = largest(logits);
  if (std::isinf(max_logit)) {
    kept.only = max_logit < 0.0f
                    ? 0
                    : static_cast<std::int32_t>(std::find(logits.begin(), logits.end(), max_logit) -
                                                logits.begin());
    return kept;
  }

  // 2. Temperature, finite and > 0 here: the constructor validated params.
  // The logits become (v - max) / temperature, which softmax cannot tell
  // from v / temperature. Dividing v itself by a tiny temperature can push
  // distinct logits to +inf, where they tie and the lowest id wins instead
  // of the largest logit; v - max <= 0, so the quotient can only round down
  // to -inf, probability 0, while the largest logit stays at exactly 0.
  // A NaN logit becomes -inf, an impossible token, so that every ordering
  // below is a strict total order.
  //
  // Top-1 cannot depend on the temperature, but dividing by a huge one can
  // round a logit just below the max to -0, a tie with the max's 0 that the
  // lowest id would win, so top_k = 1 does not divide at all.
  const float temperature = params.top_k == 1 ? 1.0f : params.temperature;
  const auto scaled = [max_logit, temperature](float v) {
    v = (v - max_logit) / temperature;
    return std::isnan(v) ? kNegInf : v;
  };

  float* const x = logits.data();
  const std::size_t n = logits.size();
  const std::size_t k = params.top_k > 0 && static_cast<std::uint64_t>(params.top_k) < n
                            ? static_cast<std::size_t>(params.top_k)
                            : n;
  const bool top_p = params.top_p < 1.0f;
  std::vector<std::int32_t>& ids = kept.ids;

  if (k == n) {
    // No top-k: every id is a candidate, in id order, and needs no list. The
    // temperature and the softmax's exp below run in one pass, the weights
    // summed in id order as they come: each weight is the float the two
    // passes made, and the sum is theirs, addition for addition.
    kept.walk = detail::Walk(n);
    const double total = kept.walk.sum([&](std::size_t i) {
      x[i] = std::exp(scaled(x[i]));
      return x[i];
    });
    if (!top_p) {
      kept.all = true;
      kept.total = total;
      return kept;
    }
    // 4. Top-p, as below, on the ids in index order.
    ids.resize(n);
    std::iota(ids.begin(), ids.end(), 0);
    kept.total = keep_nucleus(ids, x, static_cast<double>(params.top_p) * total, false);
    return kept;
  }

  for (float& v : logits) v = scaled(v);

  // 3. Top-k: a selection, not a sort of the whole vocabulary. Sorting the k
  // survivors gives an order that does not depend on how nth_element arranged
  // them, so the sums and the walk below are the same on every platform.
  ids.resize(n);
  std::iota(ids.begin(), ids.end(), 0);
  const Descending order{x};
  std::nth_element(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(k), ids.end(), order);
  ids.resize(k);
  std::sort(ids.begin(), ids.end(), order);

  // Unnormalized softmax weights, written over the logits (they are scratch).
  // The largest logit is now 0, and always among the candidates.
  double total = 0.0;
  for (const std::int32_t id : ids) {
    x[id] = std::exp(x[id]);
    total += x[id];
  }

  // 4. Top-p: the shortest descending prefix holding top_p of the mass. A
  // weight is exp(logit - max), monotonic in the logit, so ordering by weight
  // agrees with ordering by logit except between logits exp rounds together.
  if (top_p) total = keep_nucleus(ids, x, static_cast<double>(params.top_p) * total, true);
  kept.total = total;
  return kept;
}

/// distribution()'s probability for a kept id of weight `weight`.
float normalized(float weight, double total) {
  return static_cast<float>(static_cast<double>(weight) / total);
}

}  // namespace

void SamplingParams::validate() const {
  // A NaN temperature makes every logit NaN; an infinite one or an infinite
  // penalty can still make one (inf / inf, 0 * inf).
  if (!std::isfinite(temperature)) {
    fail("temperature must be finite, got " + format_float(temperature));
  }
  if (top_k < 0) fail("top_k must be >= 0, got " + std::to_string(top_k));
  // Negated comparison so that NaN is rejected too.
  if (!(top_p > 0.0f)) fail("top_p must be > 0, got " + format_float(top_p));
  if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f) {
    fail("repetition_penalty must be finite and > 0, got " + format_float(repetition_penalty));
  }
}

std::string SamplingParams::to_string() const {
  return "temperature=" + format_float(temperature) + " top_k=" + std::to_string(top_k) +
         " top_p=" + format_float(top_p) +
         " repetition_penalty=" + format_float(repetition_penalty) +
         " seed=" + std::to_string(seed);
}

Sampler::Sampler(const SamplingParams& params) : params_(params), rng_(params.seed) {
  params_.validate();
}

std::int32_t Sampler::sample(std::span<float> logits, std::span<const std::int32_t> history) {
  const detail::Kept kept = keep(params_, logits, history, "Sampler::sample");
  if (kept.only >= 0) return kept.only;

  // 5. One multinomial draw: the first token whose cumulative weight exceeds
  // u * total, so a zero-weight token can never be picked.
  const float* const x = logits.data();
  const double target = uniform01(rng_) * kept.total;
  if (kept.all) {
    // Every id, in id order: the walk keep() summed, from its block.
    const std::size_t i = kept.walk.find(target, [x](std::size_t j) { return x[j]; });
    return static_cast<std::int32_t>(std::min(i, logits.size() - 1));  // the last: as below
  }
  double cumulative = 0.0;
  for (const std::int32_t id : kept.ids) {
    cumulative += x[id];
    if (target < cumulative) return id;
  }
  return kept.ids.back();  // unreachable: target < total, and this walk sums to exactly total
}

// ---------------------------------------------------------------------------
// The speculative decoder's view of the same stages
// ---------------------------------------------------------------------------

void Sampler::distribution(std::span<const float> logits, std::span<const std::int32_t> history,
                           std::span<float> probs) const {
  // probs is the stages' scratch, as the logits are sample()'s.
  detail::RowDistribution(*this, logits, history, probs).write();
}

std::int32_t Sampler::sample_from(std::span<const float> weights) {
  if (weights.empty()) throw std::invalid_argument("Sampler::sample_from: weights is empty");
  if (weights.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("Sampler::sample_from: " + std::to_string(weights.size()) +
                                " weights do not fit int32 token ids");
  }
  // Everything is checked before the RNG moves, so a rejected call leaves the
  // sequence of draws as it was.
  detail::Walk walk(weights.size());
  const double total = walk.sum([&](std::size_t i) {
    // Negated comparison so that NaN is rejected too.
    if (!(weights[i] >= 0.0f) || std::isinf(weights[i])) {
      throw std::invalid_argument("Sampler::sample_from: weight " + std::to_string(i) + " is " +
                                  format_float(weights[i]) +
                                  ", but weights must be finite and >= 0");
    }
    return weights[i];
  });
  if (!(total > 0.0)) throw std::invalid_argument("Sampler::sample_from: the weights sum to 0");
  return detail::draw(*this, weights, total, walk);
}

double Sampler::uniform() { return uniform01(rng_); }

void Sampler::reset() { rng_.seed(params_.seed); }

// ---------------------------------------------------------------------------
// sampler_detail.h: the calls the speculative decoder fuses
// ---------------------------------------------------------------------------

namespace detail {

std::int32_t sample_row(Sampler& sampler, std::span<const float> logits,
                        std::span<const std::int32_t> history, std::vector<float>& scratch) {
  const SamplingParams& params = sampler.params();
  if (params.temperature <= 0.0f && params.repetition_penalty == 1.0f) {
    // keep() on these params: its checks, no penalty, then the argmax of the
    // logits as they came. The history is not read.
    check_logits(logits, "Sampler::sample");
    return argmax(logits);
  }
  scratch.assign(logits.begin(), logits.end());
  return sampler.sample(scratch, history);
}

std::int32_t draw(Sampler& sampler, std::span<const float> weights, double total,
                  const Walk& walk) {
  // The walk sums in the same order as `total` was taken, so it ends at
  // exactly total, and target < total: some positive weight takes the draw.
  // Adding a zero leaves the sum as it was, so a zero-weight id never does.
  const double target = sampler.uniform() * total;
  const std::size_t i = walk.find(target, [&](std::size_t j) { return weights[j]; });
  if (i < weights.size()) return static_cast<std::int32_t>(i);
  // Unreachable, as in sample(): the last id with weight.
  for (std::size_t j = weights.size(); j-- > 0;) {
    if (weights[j] != 0.0f) return static_cast<std::int32_t>(j);
  }
  return 0;
}

RowDistribution::RowDistribution(const Sampler& sampler, std::span<const float> logits,
                                 std::span<const std::int32_t> history, std::span<float> scratch)
    : row_(scratch) {
  if (logits.empty()) throw std::invalid_argument("Sampler::distribution: logits is empty");
  if (scratch.size() != logits.size()) {
    throw std::invalid_argument("Sampler::distribution: probs has " +
                                std::to_string(scratch.size()) + " entries for " +
                                std::to_string(logits.size()) + " logits");
  }
  // Copying a span onto itself would be undefined, and is not needed.
  if (scratch.data() != logits.data()) std::copy(logits.begin(), logits.end(), scratch.begin());
  kept_ = keep(sampler.params(), scratch, history, "Sampler::distribution");
}

float RowDistribution::prob(std::int32_t id) const {
  if (kept_.only >= 0) return id == kept_.only ? 1.0f : 0.0f;
  if (!kept_.all && std::find(kept_.ids.begin(), kept_.ids.end(), id) == kept_.ids.end()) {
    return 0.0f;
  }
  const float v = row_[static_cast<std::size_t>(id)];
  return normalized_ ? v : normalized(v, kept_.total);
}

void RowDistribution::sort_ids() {
  if (ascending_) return;
  std::vector<std::int32_t>& ids = kept_.ids;
  const std::size_t n = row_.size();
  if (ids.size() <= n / 128) {
    std::sort(ids.begin(), ids.end());
  } else {
    // A bitmap of the vocabulary, O(n / 64 + m) for m ids (distinct by
    // construction), where sorting a large nucleus would be O(m log m).
    std::vector<std::uint64_t> bits((n + 63) / 64, 0);
    for (const std::int32_t id : ids) {
      const auto at = static_cast<std::size_t>(id);
      bits[at / 64] |= std::uint64_t{1} << (at % 64);
    }
    std::size_t j = 0;
    for (std::size_t w = 0; w < bits.size(); ++w) {
      for (std::uint64_t b = bits[w]; b != 0; b &= b - 1) {
        const auto bit = static_cast<std::size_t>(std::countr_zero(b));
        ids[j++] = static_cast<std::int32_t>(w * 64 + bit);
      }
    }
  }
  ascending_ = true;
}

std::int32_t RowDistribution::sample_from(Sampler& sampler, std::int32_t skip) {
  // A one-hot row sums to 1, and its id takes the draw whatever the RNG
  // output, which is still consumed.
  if (kept_.only >= 0) {
    if (kept_.only == skip) return -1;
    sampler.uniform();
    return kept_.only;
  }

  // Sampler::sample_from sums the written-out row in id order and walks it
  // the same way. Every dropped id is 0 there, which adds nothing to a sum
  // and is never drawn, so the kept ids alone, in id order, give the same
  // total, the same running sums and the same id. A kept id's probability is
  // computed on the first pass and stored over its weight.
  float* const p = row_.data();
  const bool fresh = !normalized_;
  normalized_ = true;
  const auto finish = [&](std::size_t n, auto id_at) -> std::int32_t {
    const auto term = [&](std::size_t j) {
      const std::int32_t id = id_at(j);
      return id == skip ? 0.0f : p[static_cast<std::size_t>(id)];
    };
    Walk walk(n);
    const double total = walk.sum([&](std::size_t j) {
      if (fresh) {
        const auto at = static_cast<std::size_t>(id_at(j));
        p[at] = normalized(p[at], kept_.total);
      }
      return term(j);
    });
    if (!(total > 0.0)) return -1;
    const double target = sampler.uniform() * total;
    const std::size_t found = walk.find(target, term);
    if (found < n) return id_at(found);
    for (std::size_t j = n; j-- > 0;) {  // unreachable, as in Sampler::sample_from
      if (term(j) != 0.0f) return id_at(j);
    }
    return id_at(0);
  };
  if (kept_.all) {
    return finish(row_.size(), [](std::size_t j) { return static_cast<std::int32_t>(j); });
  }
  sort_ids();
  const std::vector<std::int32_t>& ids = kept_.ids;
  return finish(ids.size(), [&ids](std::size_t j) { return ids[j]; });
}

void RowDistribution::write() {
  float* const p = row_.data();
  const std::size_t n = row_.size();
  if (kept_.only >= 0) {
    std::fill(p, p + n, 0.0f);
    p[static_cast<std::size_t>(kept_.only)] = 1.0f;
    return;
  }
  // Stage 5's softmax: each kept weight over their sum, in place.
  if (!normalized_) {
    if (kept_.all) {
      for (std::size_t i = 0; i < n; ++i) p[i] = normalized(p[i], kept_.total);
    } else {
      for (const std::int32_t id : kept_.ids) {
        const auto at = static_cast<std::size_t>(id);
        p[at] = normalized(p[at], kept_.total);
      }
    }
    normalized_ = true;
  }
  if (kept_.all) return;
  // The dropped ids still hold the stages' scratch values: zero the gaps
  // between the kept ones.
  sort_ids();
  std::size_t from = 0;
  for (const std::int32_t id : kept_.ids) {
    const auto at = static_cast<std::size_t>(id);
    std::fill(p + from, p + at, 0.0f);
    from = at + 1;
  }
  std::fill(p + from, p + n, 0.0f);
}

}  // namespace detail

}  // namespace minillm
