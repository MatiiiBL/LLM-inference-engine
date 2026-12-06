// Sampler — the mathematics and the determinism, without the model.
//
// There is no golden data for this module: HF's sampling draws from torch's
// generator, which is not a property worth reproducing. Every case below is
// built so that the right answer is known by construction, and every draw
// uses a fixed seed, so a statistical bound is a deterministic check with
// headroom rather than something that can flake.
//
// ops::argmax is not linkable from here (this test links minillm_sampling
// only), so greedy results are compared against its documented rule instead:
// the first NaN if there is one, else the first index of the maximum, i.e.
// std::max_element.
//
// distribution(), sample_from() and uniform() (speculative decoding) are
// checked here where the answer is exact: one-hot rows, the support, the
// probabilities against a double-precision reference, and draws pinned to
// mt19937_64's output. That sample() draws from distribution() statistically
// is tests/speculative's job, next to the other chi-square tests.
//
// The fast paths (keep()'s top_k = 0 pass, the block-marked walks, the fused
// calls of src/sampling/sampler_detail.h) are held, at the end, to a verbatim
// copy of the code before them (common/legacy_sampler.h): the same ids from
// the same seeds, the same probabilities bit for bit, the same RNG outputs
// consumed and the same exceptions, over every stage combination and the
// rows each stage treats differently.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../src/sampling/sampler_detail.h"
#include "common/allclose.h"
#include "common/legacy_sampler.h"
#include "common/random.h"
#include "common/tolerances.h"
#include "minillm/sampler.h"

using namespace minillm;
using namespace minillm::test;

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr std::int64_t kVocab = 49152;  // SmolLM2's real vocabulary

std::vector<float> random_row(std::int64_t n, std::uint64_t seed) {
  const Tensor t = random_tensor({n}, seed);
  return std::vector<float>(t.f32(), t.f32() + t.numel());
}

/// A row with many exact ties: N(0, 1) samples rounded to multiples of 0.5.
std::vector<float> tied_row(std::int64_t n, std::uint64_t seed) {
  std::vector<float> row = random_row(n, seed);
  for (float& v : row) v = std::round(v * 2.0f) / 2.0f;
  return row;
}

/// ops::argmax's documented rule for a row without NaNs: the first index of
/// the maximum.
std::int32_t first_argmax(const std::vector<float>& row) {
  return static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
}

/// sample() treats its logits as scratch, so every call gets a fresh copy.
std::int32_t sample_copy(Sampler& sampler, const std::vector<float>& row,
                         std::span<const std::int32_t> history = {}) {
  std::vector<float> scratch = row;
  return sampler.sample(scratch, history);
}

/// How often each id comes out of `draws` seeded draws from the same row.
std::vector<std::int64_t> draw_counts(const SamplingParams& params, const std::vector<float>& row,
                                      std::int64_t draws,
                                      std::span<const std::int32_t> history = {}) {
  Sampler sampler(params);
  std::vector<std::int64_t> counts(row.size(), 0);
  for (std::int64_t i = 0; i < draws; ++i) ++counts[sample_copy(sampler, row, history)];
  return counts;
}

/// The ids that were drawn at least once.
std::set<std::int32_t> drawn(const std::vector<std::int64_t>& counts) {
  std::set<std::int32_t> ids;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] > 0) ids.insert(static_cast<std::int32_t>(i));
  }
  return ids;
}

/// Stages 1-4 written the obvious way — a full stable sort, double-precision
/// softmax. Returns the kept ids, most likely first, and leaves `logits`
/// penalized and divided by the temperature.
std::vector<std::int32_t> reference_kept(std::vector<float>& logits,
                                         std::span<const std::int32_t> history,
                                         const SamplingParams& p) {
  const std::set<std::int32_t> distinct(history.begin(), history.end());
  for (const std::int32_t id : distinct) {
    float& v = logits[static_cast<std::size_t>(id)];
    v = v > 0.0f ? v / p.repetition_penalty : v * p.repetition_penalty;
  }
  for (float& v : logits) v /= p.temperature;

  std::vector<std::int32_t> ids(logits.size());
  std::iota(ids.begin(), ids.end(), 0);
  std::stable_sort(ids.begin(), ids.end(), [&](std::int32_t a, std::int32_t b) {
    return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
  });
  if (p.top_k > 0 && static_cast<std::size_t>(p.top_k) < ids.size()) {
    ids.resize(static_cast<std::size_t>(p.top_k));
  }
  if (p.top_p < 1.0f) {
    const double max_logit = logits[static_cast<std::size_t>(ids[0])];
    double total = 0.0;
    for (const std::int32_t id : ids) {
      total += std::exp(logits[static_cast<std::size_t>(id)] - max_logit);
    }
    double cumulative = 0.0;
    std::size_t keep = 0;
    while (keep < ids.size()) {
      cumulative += std::exp(logits[static_cast<std::size_t>(ids[keep])] - max_logit) / total;
      ++keep;
      if (cumulative >= p.top_p) break;
    }
    ids.resize(keep);
  }
  return ids;
}

/// The ids a correct sampler is allowed to return.
std::set<std::int32_t> reference_support(std::vector<float> logits,
                                         std::span<const std::int32_t> history,
                                         const SamplingParams& p) {
  const std::vector<std::int32_t> ids = reference_kept(logits, history, p);
  return {ids.begin(), ids.end()};
}

/// The probability of each id: the double-precision softmax over the kept
/// ids, 0 elsewhere.
std::vector<float> reference_distribution(std::vector<float> logits,
                                          std::span<const std::int32_t> history,
                                          const SamplingParams& p) {
  const std::vector<std::int32_t> ids = reference_kept(logits, history, p);
  const double max_logit = logits[static_cast<std::size_t>(ids[0])];
  double total = 0.0;
  for (const std::int32_t id : ids) {
    total += std::exp(logits[static_cast<std::size_t>(id)] - max_logit);
  }
  std::vector<float> probs(logits.size(), 0.0f);
  for (const std::int32_t id : ids) {
    probs[static_cast<std::size_t>(id)] =
        static_cast<float>(std::exp(logits[static_cast<std::size_t>(id)] - max_logit) / total);
  }
  return probs;
}

/// Logits whose softmax at temperature 1 is exactly `probs`.
std::vector<float> logits_for(const std::vector<double>& probs) {
  std::vector<float> row;
  for (const double p : probs) row.push_back(static_cast<float>(std::log(p)));
  return row;
}

SamplingParams with_temperature(float temperature, std::uint64_t seed = 42) {
  SamplingParams p;
  p.temperature = temperature;
  p.seed = seed;
  return p;
}

}  // namespace

// --- parameters -------------------------------------------------------------

TEST_CASE("SamplingParams defaults are greedy") {
  const SamplingParams params;
  CHECK(params.temperature == 0.0f);
  CHECK(params.top_k == 0);
  CHECK(params.top_p == 1.0f);
  CHECK(params.repetition_penalty == 1.0f);
  CHECK(params.seed == 42);
  CHECK_NOTHROW(params.validate());
}

TEST_CASE("SamplingParams::validate rejects out-of-range knobs") {
  const auto rejects = [](auto mutate) {
    SamplingParams p;
    mutate(p);
    CHECK_THROWS_AS(p.validate(), std::invalid_argument);
    CHECK_THROWS_AS(Sampler{p}, std::invalid_argument);
  };
  rejects([](SamplingParams& p) { p.temperature = kNaN; });
  rejects([](SamplingParams& p) { p.temperature = kInf; });
  rejects([](SamplingParams& p) { p.temperature = -kInf; });
  rejects([](SamplingParams& p) { p.top_k = -1; });
  rejects([](SamplingParams& p) { p.top_p = 0.0f; });
  rejects([](SamplingParams& p) { p.top_p = -0.5f; });
  rejects([](SamplingParams& p) { p.top_p = kNaN; });
  rejects([](SamplingParams& p) { p.repetition_penalty = 0.0f; });
  rejects([](SamplingParams& p) { p.repetition_penalty = -1.2f; });
  rejects([](SamplingParams& p) { p.repetition_penalty = kNaN; });
  rejects([](SamplingParams& p) { p.repetition_penalty = kInf; });

  // The disabling values and the far ends of the valid range are all fine.
  SamplingParams p;
  p.temperature = -1.0f;
  p.top_k = 1;
  p.top_p = 1.5f;
  p.repetition_penalty = 0.5f;
  CHECK_NOTHROW(p.validate());
  p.top_p = 1e-9f;
  p.top_k = std::numeric_limits<std::int64_t>::max();
  CHECK_NOTHROW(p.validate());
}

TEST_CASE("non-finite params throw instead of quietly returning token 0") {
  // validate() used to accept each of these, and sample() then returned
  // token 0 where every finite value gives another answer.
  const auto throws = [](const SamplingParams& p, std::vector<float> row,
                         std::vector<std::int32_t> history) {
    CHECK_THROWS_AS(Sampler(p).sample(row, history), std::invalid_argument);
  };
  // NaN temperature: every logit became NaN, then -inf, and the first one
  // won, though token 0 is impossible.
  throws(with_temperature(kNaN), {-kInf, 0.0f, 1.0f}, {});
  // Infinite temperature: inf / inf = NaN took the infinite logit, which
  // otherwise takes all the mass, out of play.
  throws(with_temperature(kInf), {1.0f, kInf}, {});
  // Infinite penalty: the penalized zero became 0 * inf = NaN, which greedy
  // argmax then never picked.
  SamplingParams penalized;
  penalized.repetition_penalty = kInf;
  throws(penalized, {-1.0f, 0.0f}, {1});
}

TEST_CASE("SamplingParams::to_string names every knob") {
  SamplingParams p;
  CHECK(p.to_string() == "temperature=0 top_k=0 top_p=1 repetition_penalty=1 seed=42");
  p.temperature = 0.7f;
  p.top_k = 40;
  p.top_p = 0.95f;
  p.repetition_penalty = 1.1f;
  p.seed = 18446744073709551615ULL;
  CHECK(p.to_string() ==
        "temperature=0.7 top_k=40 top_p=0.95 repetition_penalty=1.1 seed=18446744073709551615");
}

TEST_CASE("sample() rejects empty logits and history ids outside the vocabulary") {
  Sampler greedy(SamplingParams{});
  std::vector<float> empty;
  CHECK_THROWS_AS(greedy.sample(empty, {}), std::invalid_argument);

  Sampler warm(with_temperature(1.0f));
  CHECK_THROWS_AS(warm.sample(empty, {}), std::invalid_argument);

  SamplingParams penalized;
  penalized.repetition_penalty = 1.3f;
  Sampler sampler(penalized);
  std::vector<float> row{0.1f, 0.2f, 0.3f, 0.4f};
  CHECK_THROWS_AS(sampler.sample(row, std::vector<std::int32_t>{1, 4}), std::out_of_range);
  CHECK_THROWS_AS(sampler.sample(row, std::vector<std::int32_t>{-1, 2}), std::out_of_range);
  CHECK_NOTHROW(sampler.sample(row, std::vector<std::int32_t>{0, 3}));
}

// --- greedy -----------------------------------------------------------------

TEST_CASE("temperature <= 0 is argmax, ties included") {
  for (const float temperature : {0.0f, -1.0f}) {
    for (std::uint64_t seed = 0; seed < 8; ++seed) {
      for (const std::vector<float>& row : {random_row(1000, seed), tied_row(64, seed)}) {
        // top_k and top_p are ignored by greedy decoding.
        SamplingParams p = with_temperature(temperature, seed);
        p.top_k = 3;
        p.top_p = 0.5f;
        Sampler sampler(p);
        CHECK(sample_copy(sampler, row) == first_argmax(row));
      }
    }
  }
  Sampler sampler(SamplingParams{});
  CHECK(sample_copy(sampler, {7.0f}) == 0);
  CHECK(sample_copy(sampler, {1.0f, 1.0f, 1.0f}) == 0);
  CHECK(sample_copy(sampler, {-3.0f, 2.0f, -1.0f, 2.0f}) == 1);
  CHECK(sample_copy(sampler, random_row(kVocab, 99)) == first_argmax(random_row(kVocab, 99)));
}

TEST_CASE("top_k = 1 is greedy regardless of temperature") {
  // denorm_min and FLT_MAX are the extremes: dividing by the one overflows
  // almost every logit to +-inf, and by the other underflows them to 0.
  const float tiny = std::numeric_limits<float>::denorm_min();
  const float huge = std::numeric_limits<float>::max();
  for (const float temperature : {tiny, 0.01f, 1.0f, 10.0f, 1e4f, huge}) {
    SamplingParams p = with_temperature(temperature);
    p.top_k = 1;
    Sampler sampler(p);
    for (std::uint64_t seed = 0; seed < 8; ++seed) {
      for (const std::vector<float>& row : {random_row(1000, seed), tied_row(64, seed)}) {
        CHECK(sample_copy(sampler, row) == first_argmax(row));
      }
    }
  }
  // Logits around 30 at a subnormal temperature: all three overflow to +inf.
  SamplingParams p = with_temperature(1e-38f);
  p.top_k = 1;
  Sampler sampler(p);
  CHECK(sample_copy(sampler, {29.0f, 30.0f, 28.5f}) == 1);
  // One ulp below the max, divided by FLT_MAX: -2^-24 / FLT_MAX rounds to -0,
  // which ties with the max at 0 unless top-1 skips the division.
  p.temperature = huge;
  Sampler flat(p);
  CHECK(sample_copy(flat, {std::nextafter(1.0f, 0.0f), 1.0f}) == 1);
}

TEST_CASE("greedy decoding returns the first NaN, as torch.argmax does") {
  // torch.argmax counts a NaN as greater than every number, +inf included.
  // Each expected id is torch 2.14.1's answer for the same row.
  struct Case {
    const char* name;
    std::vector<float> row;
    std::int32_t expected;
  };
  const Case cases[] = {
      {"NaN first", {kNaN, 1.0f, 3.0f, 2.0f}, 0},
      {"NaN in the middle", {1.0f, 3.0f, kNaN, 2.0f}, 2},
      {"NaN last", {1.0f, 3.0f, 2.0f, kNaN}, 3},
      {"several NaNs", {1.0f, kNaN, 3.0f, kNaN, 2.0f, kNaN}, 1},
      {"+inf before the NaN", {1.0f, kInf, kNaN, 2.0f}, 2},
      {"+inf after the NaN", {1.0f, kNaN, kInf, 2.0f}, 1},
      {"NaN among -inf", {-kInf, -kInf, kNaN, -kInf}, 2},
      {"all NaN", {kNaN, kNaN, kNaN, kNaN}, 0},
      {"a lone NaN", {kNaN}, 0},
  };
  for (const float temperature : {0.0f, -1.0f}) {
    Sampler sampler(with_temperature(temperature));
    for (const Case& c : cases) {
      CHECK_MESSAGE(sample_copy(sampler, c.row) == c.expected,
                    c.name << " at temperature " << temperature);
    }
  }
  // The penalty runs first and leaves a NaN a NaN.
  SamplingParams penalized;
  penalized.repetition_penalty = 1.3f;
  Sampler sampler(penalized);
  const std::vector<std::int32_t> history = {1, 3};
  CHECK(sample_copy(sampler, {1.0f, 3.0f, 2.0f, kNaN}, history) == 3);

  // Sampling is not greedy decoding, even at top_k = 1: there a NaN is an
  // impossible token, as in "NaN and infinite logits never break a draw".
  SamplingParams top1 = with_temperature(1.0f);
  top1.top_k = 1;
  Sampler drawing(top1);
  CHECK(sample_copy(drawing, {1.0f, kNaN, 3.0f, 2.0f}) == 2);
}

TEST_CASE("as the temperature goes to 0+, every draw is the argmax") {
  // Once (runner-up - max) / temperature is below about -104, exp rounds
  // every weight but the largest to exactly 0, so from that temperature down
  // the draw is the argmax whatever the seed. Each temperature is checked
  // with every filter, many seeds, and several draws per seed.
  constexpr float kFltMin = std::numeric_limits<float>::min();
  std::vector<std::vector<float>> rows;
  for (std::uint64_t seed = 0; seed < 3; ++seed) rows.push_back(random_row(1000, seed));
  // Dividing these by a tiny temperature overflows many logits to +inf.
  rows.push_back({29.0f, 30.0f, 28.5f});
  for (const float scale : {100.0f, 1e30f}) {
    std::vector<float> row = random_row(1000, 10);
    for (float& v : row) v = v * scale + scale / 2;
    rows.push_back(row);
  }
  // All negative, and a runner-up one ulp below the max.
  std::vector<float> close = random_row(1000, 11);
  for (float& v : close) v = -1000.0f - std::abs(v);
  close[500] = -1.0f;
  close[600] = std::nextafter(-1.0f, -2.0f);
  rows.push_back(close);

  std::vector<SamplingParams> configs;
  for (const std::int64_t top_k : {0, 2, 50}) {
    for (const float top_p : {1.0f, 0.9f}) {
      SamplingParams p;
      p.top_k = top_k;
      p.top_p = top_p;
      configs.push_back(p);
    }
  }

  for (const std::vector<float>& row : rows) {
    std::vector<float> sorted = row;
    std::sort(sorted.begin(), sorted.end(), std::greater<>());
    REQUIRE(sorted[0] > sorted[1]);  // a unique maximum
    const std::int32_t expected = first_argmax(row);

    std::vector<float> temperatures;
    for (float t = (sorted[0] - sorted[1]) / 128.0f; t > kFltMin; t /= 16.0f) {
      temperatures.push_back(t);
    }
    temperatures.push_back(kFltMin);
    temperatures.push_back(std::numeric_limits<float>::denorm_min());

    for (const float temperature : temperatures) {
      for (SamplingParams p : configs) {
        p.temperature = temperature;
        for (std::uint64_t seed = 0; seed < 8; ++seed) {
          p.seed = seed;
          Sampler sampler(p);
          for (int draw = 0; draw < 4; ++draw) {
            CAPTURE(row.size());
            CAPTURE(temperature);
            CAPTURE(p.to_string());
            REQUIRE(sample_copy(sampler, row) == expected);
          }
        }
      }
    }
  }
}

// --- determinism ------------------------------------------------------------

namespace {

/// A spread of params exercising every stage.
std::vector<SamplingParams> sampling_configs(std::uint64_t seed) {
  SamplingParams plain = with_temperature(1.0f, seed);
  SamplingParams top_k = with_temperature(0.8f, seed);
  top_k.top_k = 20;
  SamplingParams top_p = with_temperature(1.2f, seed);
  top_p.top_p = 0.9f;
  SamplingParams everything = with_temperature(0.9f, seed);
  everything.top_k = 50;
  everything.top_p = 0.95f;
  everything.repetition_penalty = 1.3f;
  return {plain, top_k, top_p, everything};
}

std::vector<std::int32_t> draw_sequence(Sampler& sampler, std::int64_t vocab, int draws) {
  std::vector<std::int32_t> history;
  for (int i = 0; i < draws; ++i) {
    history.push_back(sample_copy(sampler, random_row(vocab, 1000 + static_cast<std::uint64_t>(i)),
                                  history));
  }
  return history;
}

}  // namespace

TEST_CASE("the same seed gives the same sequence across Sampler instances") {
  for (const SamplingParams& p : sampling_configs(123)) {
    Sampler a(p);
    Sampler b(p);
    const std::vector<std::int32_t> first = draw_sequence(a, 256, 100);
    CHECK(draw_sequence(b, 256, 100) == first);
    for (int i = 0; i < 5; ++i) {
      Sampler fresh(p);
      CHECK(draw_sequence(fresh, 256, 100) == first);
    }
  }
}

TEST_CASE("reset() reproduces a sequence of draws exactly") {
  for (const SamplingParams& p : sampling_configs(7)) {
    Sampler sampler(p);
    const std::vector<std::int32_t> first = draw_sequence(sampler, 256, 100);
    sampler.reset();
    CHECK(draw_sequence(sampler, 256, 100) == first);
    sampler.reset();
    CHECK(draw_sequence(sampler, 256, 100) == first);
  }
}

TEST_CASE("a different seed gives a different sequence") {
  const std::vector<SamplingParams> configs_a = sampling_configs(1);
  const std::vector<SamplingParams> configs_b = sampling_configs(2);
  for (std::size_t c = 0; c < configs_a.size(); ++c) {
    Sampler a(configs_a[c]);
    Sampler b(configs_b[c]);
    CHECK(draw_sequence(a, 256, 64) != draw_sequence(b, 256, 64));
  }
}

TEST_CASE("draws are a pure function of mt19937_64's output, on every platform") {
  // With 2^m equal logits every weight is exactly exp(0) = 1 on any libm, so
  // a draw is the top m bits of one engine output — and the standard fixes
  // mt19937_64's output sequence. This pins the whole draw path to something
  // no library or platform can change.
  constexpr int kBits = 10;
  const std::vector<float> uniform(std::size_t{1} << kBits, 0.0f);
  for (const std::uint64_t seed : {0ULL, 42ULL, 0xdeadbeefULL}) {
    for (const float temperature : {0.5f, 1.0f, 3.0f}) {
      Sampler sampler(with_temperature(temperature, seed));
      std::mt19937_64 engine(seed);
      for (int i = 0; i < 1000; ++i) {
        const auto expected = static_cast<std::int32_t>(engine() >> (64 - kBits));
        REQUIRE(sample_copy(sampler, uniform) == expected);
      }
    }
  }

  // The same holds after top-k: the survivors are walked in id order, not in
  // whatever order std::nth_element (which differs between standard
  // libraries) left them. Even ids tie at 0 and survive; odd ids are lower.
  std::vector<float> row = random_row(std::int64_t{2} << kBits, 8);
  for (std::size_t id = 0; id < row.size(); ++id) {
    row[id] = id % 2 == 0 ? 0.0f : -1.0f - std::abs(row[id]);
  }
  SamplingParams p = with_temperature(1.0f, 11);
  p.top_k = std::int64_t{1} << kBits;
  Sampler sampler(p);
  std::mt19937_64 engine(11);
  for (int i = 0; i < 1000; ++i) {
    const auto expected = static_cast<std::int32_t>(2 * (engine() >> (64 - kBits)));
    REQUIRE(sample_copy(sampler, row) == expected);
  }
}

// --- the distribution -------------------------------------------------------

TEST_CASE("a uniform row is covered uniformly") {
  constexpr std::int64_t kTokens = 32;
  constexpr std::int64_t kPerToken = 2000;
  // Each count is Binomial(64000, 1/32): mean 2000, sd ~44. +-400 is ~9 sd.
  const auto check_uniform = [](const std::vector<std::int64_t>& counts) {
    for (const std::int64_t c : counts) {
      CHECK(c > kPerToken - 400);
      CHECK(c < kPerToken + 400);
    }
  };
  check_uniform(draw_counts(with_temperature(1.0f), std::vector<float>(kTokens, 0.0f),
                            kTokens * kPerToken));
  // top_p = 1 with a huge temperature flattens any row towards uniform.
  check_uniform(
      draw_counts(with_temperature(1e6f), random_row(kTokens, 5), kTokens * kPerToken));
  // top_k past the vocabulary and top_p above 1 are both "disabled".
  SamplingParams disabled = with_temperature(1.0f);
  disabled.top_k = 1000;
  disabled.top_p = 1.5f;
  check_uniform(draw_counts(disabled, std::vector<float>(kTokens, 0.0f), kTokens * kPerToken));
}

TEST_CASE("draws follow the softmax probabilities, temperature included") {
  constexpr std::int64_t kDraws = 100000;
  const std::vector<double> probs{0.1, 0.2, 0.3, 0.4};
  const std::vector<float> row = logits_for(probs);

  // Each frequency has sd <= sqrt(0.25 / 1e5) = 0.0016; 0.01 is 6 sd.
  const auto check_frequencies = [&](const std::vector<std::int64_t>& counts,
                                     const std::vector<double>& expected) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
      CHECK(std::abs(static_cast<double>(counts[i]) / kDraws - expected[i]) < 0.01);
    }
  };
  check_frequencies(draw_counts(with_temperature(1.0f), row, kDraws), probs);

  // Temperature 2 takes the square root of each probability before renormalizing.
  std::vector<double> flattened;
  double total = 0.0;
  for (const double p : probs) total += std::sqrt(p);
  for (const double p : probs) flattened.push_back(std::sqrt(p) / total);
  check_frequencies(draw_counts(with_temperature(2.0f), row, kDraws), flattened);
}

// --- top-k and top-p --------------------------------------------------------

TEST_CASE("top-k never returns a token outside the k largest") {
  // Distinct logits in a shuffled order: the k largest are known exactly.
  constexpr std::size_t kTokens = 1000;
  constexpr std::int64_t kK = 10;
  std::vector<std::int32_t> rank(kTokens);
  std::iota(rank.begin(), rank.end(), 0);
  std::shuffle(rank.begin(), rank.end(), std::mt19937_64(3));
  std::vector<float> row(kTokens);
  std::set<std::int32_t> kept;
  for (std::size_t id = 0; id < kTokens; ++id) {
    row[id] = 0.01f * static_cast<float>(rank[id]);
    if (rank[id] >= static_cast<std::int32_t>(kTokens - kK)) kept.insert(static_cast<std::int32_t>(id));
  }

  SamplingParams p = with_temperature(5.0f);
  p.top_k = kK;
  // Every kept token shows up (so this is not secretly greedy) and nothing else does.
  CHECK(drawn(draw_counts(p, row, 5000)) == kept);

  // Ties at the boundary go to the lowest ids, exactly k survive.
  p.top_k = 2;
  CHECK(drawn(draw_counts(p, {3.0f, 2.0f, 2.0f, 2.0f, 1.0f}, 2000)) ==
        std::set<std::int32_t>{0, 1});
}

TEST_CASE("top-p keeps the shortest prefix whose mass reaches top_p") {
  // Four heavy tokens at scattered ids holding 0.95 of the mass, and 96 light
  // ones sharing the remaining 0.05. Cumulative: 0.4, 0.7, 0.9, 0.95.
  std::vector<double> probs(100, 0.05 / 96.0);
  probs[37] = 0.4;
  probs[5] = 0.3;
  probs[81] = 0.2;
  probs[60] = 0.05;
  const std::vector<float> row = logits_for(probs);

  SamplingParams p = with_temperature(1.0f);
  p.top_p = 0.85f;
  CHECK(drawn(draw_counts(p, row, 5000)) == std::set<std::int32_t>{37, 5, 81});
  p.top_p = 0.92f;
  CHECK(drawn(draw_counts(p, row, 5000)) == std::set<std::int32_t>{37, 5, 81, 60});
  // The first token alone already exceeds top_p: it is kept, and alone.
  p.top_p = 0.35f;
  CHECK(drawn(draw_counts(p, row, 2000)) == std::set<std::int32_t>{37});
}

TEST_CASE("top-p always keeps at least one token") {
  SamplingParams p = with_temperature(1.0f);
  p.top_p = 1e-9f;
  // A peaked row and a flat one; on the flat one the tie goes to the lowest id.
  std::vector<float> peaked(50, 0.0f);
  peaked[17] = 20.0f;
  CHECK(drawn(draw_counts(p, peaked, 500)) == std::set<std::int32_t>{17});
  CHECK(drawn(draw_counts(p, std::vector<float>(50, 1.0f), 500)) == std::set<std::int32_t>{0});
  for (std::uint64_t seed = 0; seed < 8; ++seed) {
    const std::vector<float> row = random_row(1000, seed);
    CHECK(drawn(draw_counts(p, row, 20)) == std::set<std::int32_t>{first_argmax(row)});
  }
}

// --- repetition penalty -----------------------------------------------------
//
// Observed through greedy decoding: each case is built so that the argmax
// flips if the penalty is computed wrongly.

TEST_CASE("the repetition penalty divides positive logits and multiplies negative ones") {
  SamplingParams p;
  p.repetition_penalty = 2.0f;
  Sampler sampler(p);
  const std::vector<std::int32_t> history{0};

  // 4 / 2 = 2 < 3. Multiplying would give 8 and keep token 0.
  CHECK(sample_copy(sampler, {4.0f, 3.0f}, history) == 1);
  // -1 * 2 = -2 < -1.5. Dividing would give -0.5 and keep token 0.
  CHECK(sample_copy(sampler, {-1.0f, -1.5f}, history) == 1);
  // Zero stays zero either way.
  CHECK(sample_copy(sampler, {0.0f, -0.1f}, history) == 0);

  // A penalty below 1 encourages repeats: 2 / 0.5 = 4 > 3.
  p.repetition_penalty = 0.5f;
  Sampler encouraging(p);
  CHECK(sample_copy(encouraging, {2.0f, 3.0f}, history) == 0);
}

TEST_CASE("the repetition penalty touches only history ids, each once") {
  SamplingParams p;
  p.repetition_penalty = 2.0f;
  Sampler sampler(p);

  // Only token 1 is penalized: 4 -> 2, and 3.5 wins. Penalizing every token
  // would leave token 1 on top.
  CHECK(sample_copy(sampler, {3.0f, 4.0f, 3.5f}, std::vector<std::int32_t>{1}) == 2);

  // Token 0 appears three times but is divided once: 4 / 1.5 = 2.67 > 2.5.
  // Twice would already give 1.78 and hand the argmax to token 1.
  p.repetition_penalty = 1.5f;
  Sampler once(p);
  CHECK(sample_copy(once, {4.0f, 2.5f}, std::vector<std::int32_t>{0, 0, 0}) == 0);
  CHECK(sample_copy(once, {4.0f, 2.5f, 1.0f}, std::vector<std::int32_t>{2, 0, 2, 0, 2}) == 0);

  // With no history, nothing changes.
  CHECK(sample_copy(once, {4.0f, 2.5f}, {}) == 0);
}

// --- stage order ------------------------------------------------------------
//
// Each case gives a different answer if two adjacent stages are swapped.
// Penalty and temperature are the exception: temperature is a division by a
// positive number, which preserves the sign the penalty branches on, so
// (l / p) / T == (l / T) / p and no input can tell those two orders apart.
// What is observable is that the penalty runs before the filters, and before
// the greedy short-circuit.

TEST_CASE("stage order: the penalty applies under greedy decoding") {
  SamplingParams p;
  p.repetition_penalty = 2.0f;
  Sampler sampler(p);
  CHECK(sample_copy(sampler, {4.0f, 3.0f}, std::vector<std::int32_t>{0}) == 1);
}

TEST_CASE("stage order: the penalty runs before top-k") {
  // Penalized first, token 0 drops to 2.5 and top-1 keeps token 1. With top-k
  // first, token 0 would be the only candidate left and come out every time.
  SamplingParams p = with_temperature(1.0f);
  p.top_k = 1;
  p.repetition_penalty = 2.0f;
  CHECK(drawn(draw_counts(p, {5.0f, 4.9f, 1.0f, 0.5f}, 200, std::vector<std::int32_t>{0})) ==
        std::set<std::int32_t>{1});
}

TEST_CASE("stage order: temperature runs before top-p") {
  // At T = 1 the split is 0.6 / 0.4 and top_p = 0.55 keeps token 0 alone. At
  // T = 4 it flattens to 0.525 / 0.475, so top-p must keep both.
  SamplingParams p = with_temperature(4.0f);
  p.top_p = 0.55f;
  const std::vector<std::int64_t> counts = draw_counts(p, logits_for({0.6, 0.4}), 4000);
  CHECK(counts[1] > 1500);  // expected ~1900
}

TEST_CASE("stage order: top-k runs before top-p") {
  // Full row: 0.3, 0.25, 0.2 and 97 tokens sharing 0.25. After top_k = 2 the
  // survivors renormalize to 0.545 / 0.455, so top_p = 0.5 keeps token 0
  // alone. Top-p on the full row would keep tokens 0 and 1.
  std::vector<double> probs(100, 0.25 / 97.0);
  probs[0] = 0.3;
  probs[1] = 0.25;
  probs[2] = 0.2;
  SamplingParams p = with_temperature(1.0f);
  p.top_k = 2;
  p.top_p = 0.5f;
  CHECK(drawn(draw_counts(p, logits_for(probs), 2000)) == std::set<std::int32_t>{0});
}

// --- the real vocabulary and degenerate rows --------------------------------

TEST_CASE("a [49152] row: every stage, and only allowed tokens") {
  const std::vector<std::int32_t> history = random_ids(64, kVocab, 77);
  for (const SamplingParams& p : sampling_configs(2024)) {
    const std::vector<float> row = random_row(kVocab, 4242);
    const std::set<std::int32_t> allowed = reference_support(row, history, p);
    Sampler sampler(p);
    for (int i = 0; i < 100; ++i) {
      const std::int32_t id = sample_copy(sampler, row, history);
      CHECK(allowed.count(id) == 1);
    }
  }
}

TEST_CASE("NaN and infinite logits never break a draw") {
  SamplingParams p = with_temperature(1.0f);
  // A NaN is an impossible token.
  CHECK(drawn(draw_counts(p, {kNaN, 1.0f, kNaN, 0.5f}, 500)) == std::set<std::int32_t>{1, 3});
  // Nothing is possible: the lowest id, as argmax gives for all -inf. Here a
  // NaN counts as -inf, unlike in greedy decoding.
  CHECK(drawn(draw_counts(p, std::vector<float>(8, -kInf), 10)) == std::set<std::int32_t>{0});
  Sampler nothing(p);
  CHECK(sample_copy(nothing, {kNaN, -kInf, kNaN}) == 0);
  CHECK(sample_copy(nothing, std::vector<float>(4, kNaN)) == 0);
  // An infinite logit takes all the mass; the first one wins.
  CHECK(drawn(draw_counts(p, {1.0f, kInf, 2.0f, kInf}, 10)) == std::set<std::int32_t>{1});
  // -inf tokens are never drawn, whatever the filters.
  p.top_k = 3;
  p.top_p = 0.99f;
  CHECK(drawn(draw_counts(p, {-kInf, 0.0f, -kInf, 0.0f}, 500)) == std::set<std::int32_t>{1, 3});
}

// --- distribution(), sample_from() and uniform() ----------------------------
//
// The speculative decoder's view of the same stages. What is exact is checked
// exactly here; tests/speculative checks with chi-square that sample()'s
// draws follow distribution(), for every stage combination.

namespace {

std::vector<float> distribution_of(const Sampler& sampler, const std::vector<float>& row,
                                   std::span<const std::int32_t> history = {}) {
  std::vector<float> probs(row.size(), -1.0f);  // every entry must be written
  sampler.distribution(row, history, probs);
  return probs;
}

/// True if `probs` is exactly 1 at `id` and exactly 0 everywhere else.
bool one_hot_at(const std::vector<float>& probs, std::int32_t id) {
  for (std::size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] != (static_cast<std::int32_t>(i) == id ? 1.0f : 0.0f)) return false;
  }
  return true;
}

std::set<std::int32_t> support(const std::vector<float>& probs) {
  std::set<std::int32_t> ids;
  for (std::size_t i = 0; i < probs.size(); ++i) {
    if (probs[i] > 0.0f) ids.insert(static_cast<std::int32_t>(i));
  }
  return ids;
}

/// Engine output i of mt19937_64(seed), as uniform() maps it.
std::vector<double> engine_uniforms(std::uint64_t seed, int count) {
  std::mt19937_64 engine(seed);
  std::vector<double> u;
  for (int i = 0; i < count; ++i) u.push_back(static_cast<double>(engine() >> 11) * 0x1.0p-53);
  return u;
}

}  // namespace

TEST_CASE("distribution is one-hot at sample()'s id wherever sample() takes no draw") {
  // Greedy, with ties and with the penalty, which runs first.
  for (const float temperature : {0.0f, -1.0f}) {
    for (std::uint64_t seed = 0; seed < 8; ++seed) {
      for (const float penalty : {1.0f, 1.5f}) {
        SamplingParams p = with_temperature(temperature, seed);
        p.top_k = 3;
        p.top_p = 0.5f;
        p.repetition_penalty = penalty;
        Sampler sampler(p);
        const std::vector<std::int32_t> history = random_ids(10, 64, seed);
        for (const std::vector<float>& row : {random_row(64, seed), tied_row(64, seed)}) {
          CHECK(one_hot_at(distribution_of(sampler, row, history),
                           sample_copy(sampler, row, history)));
        }
      }
    }
  }
  // NaN under greedy decoding: the first NaN, as torch.argmax.
  Sampler greedy(SamplingParams{});
  for (const std::vector<float>& row :
       {std::vector<float>{1.0f, 3.0f, kNaN, 2.0f}, std::vector<float>{kNaN, kNaN},
        std::vector<float>{-kInf, kInf, kNaN}}) {
    const std::int32_t id = sample_copy(greedy, row);
    CHECK(one_hot_at(distribution_of(greedy, row), id));
  }
  // Sampling with no proper distribution: every logit -inf or NaN gives id 0,
  // a +inf logit takes all the mass and the first one wins.
  for (const SamplingParams& p : sampling_configs(5)) {
    Sampler sampler(p);
    CHECK(one_hot_at(distribution_of(sampler, std::vector<float>(6, -kInf)), 0));
    CHECK(one_hot_at(distribution_of(sampler, {kNaN, -kInf, kNaN}), 0));
    CHECK(one_hot_at(distribution_of(sampler, {1.0f, kInf, 2.0f, kInf}), 1));
    CHECK(sample_copy(sampler, {1.0f, kInf, 2.0f, kInf}) == 1);
  }
}

TEST_CASE("distribution keeps exactly the ids sample() may return, with softmax weights") {
  // The stages written the obvious way, in double, against the real
  // vocabulary: the same support, and probabilities within a softmax's
  // rounding (tol::kReduction, measured on a [1, 49152] softmax).
  const std::vector<std::int32_t> history = random_ids(64, kVocab, 77);
  const std::vector<float> row = random_row(kVocab, 4242);
  std::vector<SamplingParams> configs = sampling_configs(2024);
  SamplingParams top1 = with_temperature(3.0f);
  top1.top_k = 1;
  configs.push_back(top1);
  for (const SamplingParams& p : configs) {
    CAPTURE(p.to_string());
    const Sampler sampler(p);
    const std::vector<float> probs = distribution_of(sampler, row, history);
    CHECK(support(probs) == reference_support(row, history, p));
    assert_allclose(probs, reference_distribution(row, history, p), tol::kReduction,
                    "distribution against the double-precision stages, " + p.to_string());
    double total = 0.0;
    for (const float v : probs) total += v;
    CHECK(std::abs(total - 1.0) < tol::kReduction.rtol);
  }
  // Ties at the top-k boundary go to the lowest ids, exactly as in sample().
  SamplingParams p = with_temperature(1.0f);
  p.top_k = 2;
  CHECK(support(distribution_of(Sampler(p), {3.0f, 2.0f, 2.0f, 2.0f, 1.0f})) ==
        std::set<std::int32_t>{0, 1});
  // Impossible tokens get exactly 0, whatever the filters.
  p.top_k = 3;
  p.top_p = 0.99f;
  const std::vector<float> probs = distribution_of(Sampler(p), {-kInf, 0.0f, kNaN, 0.0f});
  CHECK(probs[0] == 0.0f);
  CHECK(probs[2] == 0.0f);
  CHECK(probs[1] == 0.5f);
  CHECK(probs[3] == 0.5f);
}

TEST_CASE("distribution checks its arguments, reads logits only, and leaves the RNG alone") {
  SamplingParams p = with_temperature(1.0f, 9);
  p.repetition_penalty = 1.3f;
  Sampler sampler(p);
  std::vector<float> empty;
  std::vector<float> row{0.1f, 0.2f, 0.3f, 0.4f};
  std::vector<float> probs(4);
  std::vector<float> short_probs(3);
  CHECK_THROWS_AS(sampler.distribution(empty, {}, empty), std::invalid_argument);
  CHECK_THROWS_AS(sampler.distribution(row, {}, short_probs), std::invalid_argument);
  CHECK_THROWS_AS(sampler.distribution(row, std::vector<std::int32_t>{4}, probs),
                  std::out_of_range);
  CHECK_THROWS_AS(sampler.distribution(row, std::vector<std::int32_t>{-1}, probs),
                  std::out_of_range);

  // The logits are untouched, and the same call gives the same answer.
  const std::vector<std::int32_t> history{1, 1, 3};
  const std::vector<float> before = row;
  sampler.distribution(row, history, probs);
  CHECK(row == before);
  CHECK(distribution_of(sampler, row, history) == probs);
  // Writing over the logits themselves is allowed and gives the same answer.
  std::vector<float> in_place = row;
  sampler.distribution(in_place, history, in_place);
  CHECK(in_place == probs);

  // Nothing above drew: the next draws are a fresh sampler's.
  Sampler fresh(p);
  for (int i = 0; i < 20; ++i) CHECK(sample_copy(sampler, row) == sample_copy(fresh, row));
}

TEST_CASE("uniform() is the top 53 bits of one mt19937_64 output, as sample() uses") {
  for (const std::uint64_t seed : {0ULL, 42ULL, 0xdeadbeefULL}) {
    Sampler sampler(with_temperature(1.0f, seed));
    const std::vector<double> expected = engine_uniforms(seed, 1000);
    for (const double u : expected) REQUIRE(sampler.uniform() == u);
    sampler.reset();
    CHECK(sampler.uniform() == expected[0]);
  }
  // sample() and uniform() share the one engine: each draw takes one output.
  // With 2^10 equal logits a draw is the top 10 bits of its output.
  Sampler sampler(with_temperature(1.0f, 3));
  std::mt19937_64 engine(3);
  const std::vector<float> flat(1024, 0.0f);
  for (int i = 0; i < 100; ++i) {
    REQUIRE(sample_copy(sampler, flat) == static_cast<std::int32_t>(engine() >> 54));
    REQUIRE(sampler.uniform() == static_cast<double>(engine() >> 11) * 0x1.0p-53);
  }
}

TEST_CASE("sample_from walks the weights in id order with one engine output per draw") {
  // 2^10 equal weights: the draw is the top 10 bits of one output, on every
  // platform. Interleaved zeros are skipped, never drawn.
  constexpr int kBits = 10;
  const std::vector<float> equal(std::size_t{1} << kBits, 0.25f);
  std::vector<float> gapped(std::size_t{2} << kBits, 0.0f);
  for (std::size_t i = 0; i < gapped.size(); i += 2) gapped[i] = 3.0f;
  for (const std::uint64_t seed : {0ULL, 42ULL, 0xdeadbeefULL}) {
    Sampler sampler(with_temperature(1.0f, seed));
    std::mt19937_64 engine(seed);
    for (int i = 0; i < 500; ++i) {
      REQUIRE(sampler.sample_from(equal) == static_cast<std::int32_t>(engine() >> (64 - kBits)));
      REQUIRE(sampler.sample_from(gapped) ==
              static_cast<std::int32_t>(2 * (engine() >> (64 - kBits))));
    }
  }

  // Unnormalized: scaling every weight by a power of two scales the total,
  // the target and every partial sum exactly, so not one draw moves.
  std::vector<float> weights = random_row(50, 6);
  for (float& w : weights) w = std::abs(w);
  weights[7] = 0.0f;
  weights[30] = 0.0f;
  for (const float scale : {0x1.0p-40f, 1.0f, 0x1.0p40f}) {
    std::vector<float> scaled = weights;
    for (float& w : scaled) w *= scale;
    Sampler a(with_temperature(1.0f, 8));
    Sampler b(with_temperature(1.0f, 8));
    for (int i = 0; i < 200; ++i) REQUIRE(a.sample_from(scaled) == b.sample_from(weights));
  }
  // Zero-weight ids never come out; every other id does.
  Sampler sampler(with_temperature(1.0f, 4));
  std::set<std::int32_t> seen;
  for (int i = 0; i < 20000; ++i) seen.insert(sampler.sample_from(weights));
  std::set<std::int32_t> positive;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (weights[i] > 0.0f) positive.insert(static_cast<std::int32_t>(i));
  }
  CHECK(seen == positive);
  // A single positive weight is drawn every time.
  std::vector<float> lone(9, 0.0f);
  lone[6] = 1e-30f;
  for (int i = 0; i < 50; ++i) CHECK(sampler.sample_from(lone) == 6);
}

TEST_CASE("sample_from rejects bad weights before drawing") {
  Sampler sampler(with_temperature(1.0f, 12));
  const std::vector<float> empty;
  CHECK_THROWS_AS(sampler.sample_from(empty), std::invalid_argument);
  CHECK_THROWS_AS(sampler.sample_from(std::vector<float>{0.5f, -0.1f}), std::invalid_argument);
  CHECK_THROWS_AS(sampler.sample_from(std::vector<float>{0.5f, kNaN}), std::invalid_argument);
  CHECK_THROWS_AS(sampler.sample_from(std::vector<float>{kInf, 0.5f}), std::invalid_argument);
  CHECK_THROWS_AS(sampler.sample_from(std::vector<float>{0.0f, 0.0f, 0.0f}),
                  std::invalid_argument);
  // -0 is a zero weight, not a negative one.
  CHECK(sampler.sample_from(std::vector<float>{-0.0f, 2.0f}) == 1);
  // The rejected calls drew nothing: the one accepted call took output 0.
  CHECK(sampler.uniform() == engine_uniforms(12, 2)[1]);
}

// --- metamorphic relations -------------------------------------------------
//
// Relations between two calls that must hold whatever the right answer is:
// shifting every logit, permuting the vocabulary, scaling the logits and the
// temperature together, and the top_k and temperature extremes. Where the
// transformed logits are exact (a dyadic grid, power-of-two factors) the
// relation is checked bit for bit, draws included; elsewhere within the
// rounding of the transformation.

namespace {

/// `n` distinct logits on a grid of 1/64 in [-8, 8], in random order: every
/// shift and power-of-two scale below is exact on them.
std::vector<float> dyadic_row(std::int64_t n, std::uint64_t seed) {
  std::vector<int> grid(1025);
  std::iota(grid.begin(), grid.end(), -512);
  std::mt19937_64 rng(seed);
  for (std::size_t i = grid.size(); i > 1; --i) std::swap(grid[i - 1], grid[rng() % i]);
  std::vector<float> row;
  for (std::int64_t i = 0; i < n; ++i) {
    row.push_back(static_cast<float>(grid[static_cast<std::size_t>(i)]) / 64.0f);
  }
  return row;
}

/// Every stage combination the relations run under: greedy, low and high
/// temperatures, top-k (1 included, which skips the division), top-p, and
/// both together.
std::vector<SamplingParams> relation_configs(std::uint64_t seed) {
  std::vector<SamplingParams> out;
  for (const float temperature : {0.0f, 0.25f, 0.7f, 1.0f, 1.7f}) {
    for (const std::int64_t top_k : {0, 1, 5}) {
      for (const float top_p : {1.0f, 0.9f, 0.5f}) {
        SamplingParams p = with_temperature(temperature, seed);
        p.top_k = top_k;
        p.top_p = top_p;
        out.push_back(p);
      }
    }
  }
  return out;
}

/// A random permutation of [0, n), from mt19937_64's raw output.
std::vector<std::int32_t> random_permutation(std::int64_t n, std::uint64_t seed) {
  std::vector<std::int32_t> perm(static_cast<std::size_t>(n));
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937_64 rng(seed);
  for (std::size_t i = perm.size(); i > 1; --i) std::swap(perm[i - 1], perm[rng() % i]);
  return perm;
}

/// row with id i moved to id perm[i].
std::vector<float> permuted(const std::vector<float>& row, const std::vector<std::int32_t>& perm) {
  std::vector<float> out(row.size());
  for (std::size_t i = 0; i < row.size(); ++i) out[static_cast<std::size_t>(perm[i])] = row[i];
  return out;
}

bool same_floats(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST_CASE("metamorphic: adding a constant to every logit changes nothing, bit for bit when exact") {
  // softmax(v + c) = softmax(v), and the sampler subtracts the max before it
  // divides by the temperature, so when v + c is exact the stages see the
  // very same floats: distribution() bit for bit, and the same draws from
  // the same seed. (The repetition penalty is not shift-invariant by
  // design: it divides positive logits and multiplies negative ones.)
  for (const std::int64_t n : {2, 7, 64}) {
    const std::vector<float> row = dyadic_row(n, 300 + static_cast<std::uint64_t>(n));
    for (const float c : {16.0f, -16.0f, 1024.0f, -0.5f, 0.125f}) {
      std::vector<float> shifted = row;
      for (float& v : shifted) v += c;
      for (const SamplingParams& p : relation_configs(31)) {
        CAPTURE(p.to_string());
        CAPTURE(n);
        CAPTURE(c);
        const Sampler sampler(p);
        CHECK(same_floats(distribution_of(sampler, shifted), distribution_of(sampler, row)));
        Sampler a(p);
        Sampler b(p);
        for (int draw = 0; draw < 20; ++draw) {
          REQUIRE(sample_copy(a, shifted) == sample_copy(b, row));
        }
      }
    }
  }

  // An inexact shift moves each logit by at most half an ulp of |v| + |c|:
  // within a softmax's rounding, where no filter boundary is that close.
  const std::vector<float> row = random_row(64, 310);
  for (const float c : {2.7182817f, -3.1415927f, 0.3f}) {
    std::vector<float> shifted = row;
    for (float& v : shifted) v += c;
    for (const SamplingParams& p : relation_configs(32)) {
      if (p.top_p < 1.0f) continue;  // a nucleus boundary may sit within the rounding
      CAPTURE(p.to_string());
      CAPTURE(c);
      const Sampler sampler(p);
      assert_allclose(distribution_of(sampler, shifted), distribution_of(sampler, row),
                      tol::kReduction, "shift by " + std::to_string(c) + ", " + p.to_string());
    }
  }
}

TEST_CASE("metamorphic: permuting the vocabulary permutes the distribution, ties aside") {
  // Ids carry no meaning of their own: with id i moved to perm[i] (and the
  // history's ids with it), every probability moves along, filters and
  // penalty included. Only the documented tie rules look at ids: greedy and
  // top-k break ties towards the lowest id, so with tied logits the kept
  // values are the same and the chosen ids are the lowest that hold them.
  // Bitwise except for the order distribution() sums the kept weights in
  // (id order when nothing sorts them): within kElementwise.
  std::vector<SamplingParams> configs = relation_configs(41);
  for (SamplingParams p : relation_configs(42)) {
    p.repetition_penalty = 1.3f;
    configs.push_back(p);
  }
  for (const std::int64_t n : {5, 64, 4096}) {
    const std::vector<float> row = random_row(n, 400 + static_cast<std::uint64_t>(n));
    const std::vector<std::int32_t> history = random_ids(12, static_cast<std::int32_t>(n), 401);
    for (const std::uint64_t seed : {402ULL, 403ULL}) {
      const std::vector<std::int32_t> perm = random_permutation(n, seed);
      const std::vector<float> moved = permuted(row, perm);
      std::vector<std::int32_t> moved_history;
      for (const std::int32_t id : history) {
        moved_history.push_back(perm[static_cast<std::size_t>(id)]);
      }
      for (const SamplingParams& p : configs) {
        CAPTURE(p.to_string());
        CAPTURE(n);
        const Sampler sampler(p);
        const std::vector<float> probs = distribution_of(sampler, row, history);
        const std::vector<float> expected = permuted(probs, perm);
        const std::vector<float> got = distribution_of(sampler, moved, moved_history);
        CHECK(support(got) == support(expected));
        assert_allclose(got, expected, tol::kElementwise, "permuted, " + p.to_string());
        if (p.temperature <= 0.0f) {
          Sampler a(p);
          CHECK(sample_copy(a, moved, moved_history) ==
                perm[static_cast<std::size_t>(sample_copy(a, row, history))]);
        }
      }
    }
  }

  // Ties: the same kept values, and the lowest ids holding them.
  const std::vector<float> tied = tied_row(64, 410);
  const std::vector<std::int32_t> perm = random_permutation(64, 411);
  const std::vector<float> moved = permuted(tied, perm);
  for (const std::int64_t top_k : {0, 1, 3, 10}) {
    SamplingParams p = with_temperature(top_k == 0 ? 0.0f : 1.0f);
    p.top_k = top_k;
    CAPTURE(top_k);
    const std::set<std::int32_t> kept = support(distribution_of(Sampler(p), moved));
    std::multiset<float> kept_values;
    for (const std::int32_t id : kept) kept_values.insert(moved[static_cast<std::size_t>(id)]);
    std::multiset<float> original_values;
    for (const std::int32_t id : support(distribution_of(Sampler(p), tied))) {
      original_values.insert(tied[static_cast<std::size_t>(id)]);
    }
    CHECK(kept_values == original_values);
    // Every id left out with a kept value's tie sits above every kept id
    // that holds it.
    for (std::int32_t id = 0; id < 64; ++id) {
      if (kept.count(id) != 0) continue;
      for (const std::int32_t k : kept) {
        if (moved[static_cast<std::size_t>(k)] == moved[static_cast<std::size_t>(id)]) {
          CHECK(k < id);
        }
      }
    }
  }
}

TEST_CASE("metamorphic: top_k = V - 1 drops exactly the lowest logit; top_k >= V drops nothing") {
  // top_k = V - 1 leaves out one id: the smallest logit, the highest id
  // among tied smallest ones (ties go to the lowest ids). The rest keep
  // their weights: the same distribution as with that one logit at -inf.
  // top_k = V, V + 1 or far more takes the same path as top_k = 0, bit for
  // bit, draws included.
  for (const std::int64_t n : {2, 3, 8, 1000}) {
    std::vector<std::vector<float>> rows{random_row(n, 500 + static_cast<std::uint64_t>(n)),
                                         tied_row(n, 520 + static_cast<std::uint64_t>(n))};
    std::vector<float> with_bad = random_row(n, 540);
    with_bad[0] = -kInf;
    if (n > 2) with_bad[n - 1] = kNaN;  // a NaN logit is an impossible token too
    rows.push_back(with_bad);
    for (const std::vector<float>& row : rows) {
      for (const float temperature : {0.5f, 1.0f, 2.0f}) {
        for (const float top_p : {1.0f, 0.8f}) {
          SamplingParams all = with_temperature(temperature, 7);
          all.top_p = top_p;
          CAPTURE(n);
          CAPTURE(all.to_string());
          // The dropped id: the lowest logit (NaN counting lowest of all), the
          // highest id among ties.
          std::int32_t lowest = 0;
          for (std::int32_t i = 1; i < n; ++i) {
            const float a = row[static_cast<std::size_t>(i)];
            const float b = row[static_cast<std::size_t>(lowest)];
            if (std::isnan(a) || (!std::isnan(b) && a <= b)) lowest = i;
          }
          std::vector<float> without = row;
          without[static_cast<std::size_t>(lowest)] = -kInf;

          SamplingParams drop_one = all;
          drop_one.top_k = n - 1;
          const std::vector<float> got = distribution_of(Sampler(drop_one), row);
          CHECK(got[static_cast<std::size_t>(lowest)] == 0.0f);
          const std::vector<float> expected = distribution_of(Sampler(all), without);
          CHECK(support(got) == support(expected));
          assert_allclose(got, expected, tol::kElementwise,
                          "top_k = V - 1 against the lowest logit at -inf");
          Sampler drawer(drop_one);
          for (int draw = 0; draw < 200; ++draw) CHECK(sample_copy(drawer, row) != lowest);

          const std::vector<float> none = distribution_of(Sampler(all), row);
          for (const std::int64_t top_k : {n, n + 1, std::numeric_limits<std::int64_t>::max()}) {
            SamplingParams p = all;
            p.top_k = top_k;
            CHECK(same_floats(distribution_of(Sampler(p), row), none));
            Sampler a(p);
            Sampler b(all);
            for (int draw = 0; draw < 20; ++draw) {
              REQUIRE(sample_copy(a, row) == sample_copy(b, row));
            }
          }
        }
      }
    }
  }
}

TEST_CASE("metamorphic: the tiniest temperatures give one-hot rows, or uniform over a tied max") {
  // At a temperature of FLT_MIN or below, (v - max) / T is -inf for every
  // logit below the max, whatever the gap (one ulp included) and whatever
  // the magnitude (+-3e38 included, where v - max itself overflows): the
  // distribution is one-hot at the max, never NaN. A max tied between m ids
  // keeps all of them at weight exp(0) = 1, so it is uniform over them and
  // draws reach each, unlike greedy, which takes the lowest.
  const float flt_max = std::numeric_limits<float>::max();
  const float temperatures[] = {1e-30f, std::numeric_limits<float>::min(),
                                std::numeric_limits<float>::denorm_min()};
  std::vector<float> near = random_row(50, 600);  // N(0, 1): below 10
  near[17] = 10.0f;
  near[31] = std::nextafter(10.0f, 0.0f);
  std::vector<float> huge = random_row(50, 601);
  for (float& v : huge) v *= 1e37f;
  huge[9] = flt_max;
  huge[10] = -flt_max;
  const std::vector<std::vector<float>> rows{near, huge, dyadic_row(64, 602)};
  for (const float temperature : temperatures) {
    for (const std::vector<float>& row : rows) {
      for (const std::int64_t top_k : {0, 2}) {
        for (const float top_p : {1.0f, 0.5f}) {
          SamplingParams p = with_temperature(temperature, 8);
          p.top_k = top_k;
          p.top_p = top_p;
          CAPTURE(p.to_string());
          CHECK(one_hot_at(distribution_of(Sampler(p), row), first_argmax(row)));
        }
      }
    }
    // A max tied four ways.
    std::vector<float> tied = random_row(40, 603);
    for (const std::size_t at : {3u, 11u, 12u, 39u}) tied[at] = 5.0f;
    SamplingParams p = with_temperature(temperature, 9);
    const std::vector<float> probs = distribution_of(Sampler(p), tied);
    CHECK(support(probs) == std::set<std::int32_t>{3, 11, 12, 39});
    for (const std::int32_t id : support(probs)) {
      CHECK(probs[static_cast<std::size_t>(id)] == 0.25f);
    }
    const std::set<std::int32_t> reached = drawn(draw_counts(p, tied, 400));
    CHECK(reached == std::set<std::int32_t>{3, 11, 12, 39});
  }
}

TEST_CASE("metamorphic: scaling the logits and the temperature by a power of two changes nothing") {
  // (a v - a max) / (a T) = (v - max) / T, and a power-of-two a commutes
  // with rounding (no overflow, no underflow on these rows): the same
  // floats reach exp, so distribution() is bit for bit the same, and so are
  // the draws. Greedy (a T = 0) stays greedy, on the same argmax.
  const std::vector<std::vector<float>> rows{dyadic_row(64, 700), random_row(64, 701),
                                             random_row(4096, 702)};
  for (const std::vector<float>& row : rows) {
    for (const float a : {0x1.0p-10f, 0.5f, 4.0f, 0x1.0p20f}) {
      std::vector<float> scaled = row;
      for (float& v : scaled) v *= a;
      for (const SamplingParams& p : relation_configs(71)) {
        SamplingParams q = p;
        q.temperature = p.temperature * a;
        CAPTURE(p.to_string());
        CAPTURE(a);
        CHECK(same_floats(distribution_of(Sampler(q), scaled), distribution_of(Sampler(p), row)));
        Sampler x(q);
        Sampler y(p);
        for (int draw = 0; draw < 10; ++draw) {
          REQUIRE(sample_copy(x, scaled) == sample_copy(y, row));
        }
      }
    }
  }
}

// --- the fast paths, draw for draw against the code before them --------------

namespace {

bool same_bits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

/// Counts disagreements and keeps the first, so that a failing matrix of
/// thousands of cases reports one readable line instead of thousands.
struct Mismatches {
  std::int64_t count = 0;
  std::int64_t checked = 0;
  std::string first;

  void check(bool same, const std::string& label, const std::string& what) {
    ++checked;
    if (same) return;
    if (count++ == 0) first = label + ": " + what;
  }
};

/// Rows of n logits that the stages treat differently: plain, tied, so sharp
/// that most weights underflow to 0, with -inf holes, with a NaN, with a
/// +inf (one-hot), all -inf (one-hot), flat, and one finite logit.
std::vector<std::pair<std::string, std::vector<float>>> fast_path_rows(std::int64_t n,
                                                                        std::uint64_t seed) {
  const auto size = static_cast<std::size_t>(n);
  std::vector<std::pair<std::string, std::vector<float>>> rows;
  rows.emplace_back("normal", random_row(n, seed));
  rows.emplace_back("tied", tied_row(n, seed + 1));
  std::vector<float> sharp = random_row(n, seed + 2);
  for (float& v : sharp) v *= 40.0f;
  rows.emplace_back("sharp", sharp);
  std::vector<float> holes = random_row(n, seed + 3);
  for (std::size_t i = 1; i < size; i += 3) holes[i] = -kInf;
  rows.emplace_back("-inf holes", holes);
  std::vector<float> nan = random_row(n, seed + 4);
  nan[size / 2] = kNaN;
  rows.emplace_back("a NaN", nan);
  std::vector<float> inf = random_row(n, seed + 5);
  inf[size - 1] = kInf;
  rows.emplace_back("+inf", inf);
  rows.emplace_back("all -inf", std::vector<float>(size, -kInf));
  rows.emplace_back("flat", std::vector<float>(size, 0.0f));
  std::vector<float> lone(size, -kInf);
  lone[size / 3] = 1.5f;
  rows.emplace_back("one finite", lone);
  return rows;
}

/// Every stage on and off: greedy and three temperatures, top-k off, 1, 5
/// and past the vocabulary, top-p off, 0.9 and 0.3, a penalty or not.
std::vector<SamplingParams> fast_path_params(std::int64_t n) {
  std::vector<SamplingParams> out;
  for (const float temperature : {0.0f, 0.25f, 1.0f, 2.5f}) {
    for (const std::int64_t top_k : {std::int64_t{0}, std::int64_t{1}, std::int64_t{5}, n + 3}) {
      for (const float top_p : {1.0f, 0.9f, 0.3f}) {
        for (const float penalty : {1.0f, 1.3f}) {
          SamplingParams p;
          p.temperature = temperature;
          p.top_k = top_k;
          p.top_p = top_p;
          p.repetition_penalty = penalty;
          out.push_back(p);
        }
      }
    }
  }
  return out;
}

/// Vocabulary sizes on both sides of a walk's blocks (detail::Walk: blocks
/// of at least 64, at most 64 marks), and past the bitmap threshold of
/// RowDistribution's id sort.
constexpr std::int64_t kFastPathSizes[] = {1, 3, 64, 65, 200, 1000, 4097};

/// Calls f(label, row, history, params) for every size, row and params of
/// the matrix, each case with a seed of its own.
template <class F>
void for_each_fast_path_case(F&& f) {
  std::uint64_t seed = 0;
  for (const std::int64_t n : kFastPathSizes) {
    const std::vector<std::int32_t> history =
        random_ids(12, static_cast<std::int32_t>(n), 500 + static_cast<std::uint64_t>(n));
    for (const auto& [kind, row] : fast_path_rows(n, 100 + static_cast<std::uint64_t>(n))) {
      for (SamplingParams p : fast_path_params(n)) {
        p.seed = seed++;
        f(kind + ", n = " + std::to_string(n) + ", " + p.to_string(), row, history, p);
      }
    }
  }
}

/// The legacy sampler's sample() of a copy.
std::int32_t legacy_sample(legacy::Sampler& sampler, const std::vector<float>& row,
                           std::span<const std::int32_t> history) {
  std::vector<float> scratch = row;
  return sampler.sample(scratch, history);
}

/// The message of the E that `what` threw.
template <class E, class F>
std::string message_of(F&& what) {
  try {
    what();
  } catch (const E& e) {
    return e.what();
  } catch (...) {
    return "<another exception>";
  }
  return "<no exception>";
}

}  // namespace

TEST_CASE("fast paths: sample() draws what the code before them drew, seed for seed") {
  Mismatches m;
  for_each_fast_path_case([&](const std::string& label, const std::vector<float>& row,
                              std::span<const std::int32_t> history, const SamplingParams& p) {
    Sampler now(p);
    legacy::Sampler then(p);
    for (int draw = 0; draw < 4; ++draw) {
      const std::int32_t a = sample_copy(now, row, history);
      const std::int32_t b = legacy_sample(then, row, history);
      m.check(a == b, label,
              "draw " + std::to_string(draw) + ": " + std::to_string(a) + " vs " +
                  std::to_string(b));
    }
    // The same number of RNG outputs went into those draws.
    m.check(now.uniform() == then.uniform(), label, "the RNGs drifted apart");
  });
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " mismatches, first: " << m.first);
}

TEST_CASE("fast paths: distribution() writes, and sample_from() draws, what they did") {
  Mismatches m;
  for_each_fast_path_case([&](const std::string& label, const std::vector<float>& row,
                              std::span<const std::int32_t> history, const SamplingParams& p) {
    Sampler now(p);
    legacy::Sampler then(p);
    std::vector<float> a(row.size());
    std::vector<float> b(row.size());
    now.distribution(row, history, a);
    then.distribution(row, history, b);
    m.check(same_bits(a, b), label, "distribution() differs");
    // Over the logits' own storage too.
    std::vector<float> in_place = row;
    now.distribution(in_place, history, in_place);
    m.check(same_bits(in_place, b), label, "distribution() in place differs");
    for (int draw = 0; draw < 3; ++draw) {
      const std::int32_t x = now.sample_from(a);
      const std::int32_t y = then.sample_from(b);
      m.check(x == y, label,
              "sample_from draw " + std::to_string(draw) + ": " + std::to_string(x) + " vs " +
                  std::to_string(y));
    }
    m.check(now.uniform() == then.uniform(), label, "the RNGs drifted apart");
  });
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " mismatches, first: " << m.first);
}

TEST_CASE("fast paths: sample_from() on raw weights, and its errors, are what they were") {
  // Weights no distribution() writes: unnormalized, huge and tiny, runs of
  // zeros (and -0) at the start, the end and across block boundaries.
  Mismatches m;
  std::uint64_t seed = 900;
  for (const std::int64_t n : {1, 2, 63, 64, 65, 127, 128, 129, 4095, 4096, 4097, 9000}) {
    const auto size = static_cast<std::size_t>(n);
    std::vector<std::vector<float>> rows;
    std::vector<float> plain = random_row(n, seed++);
    for (float& w : plain) w = std::abs(w);
    rows.push_back(plain);
    std::vector<float> holes = plain;
    for (std::size_t i = 0; i < size; ++i) {
      if ((i / 7) % 3 == 0) holes[i] = i % 2 == 0 ? 0.0f : -0.0f;
    }
    if (std::all_of(holes.begin(), holes.end(), [](float w) { return w == 0.0f; })) {
      holes.back() = 1.0f;
    }
    rows.push_back(holes);
    std::vector<float> wide = plain;
    for (std::size_t i = 0; i < size; ++i) wide[i] *= i % 2 == 0 ? 1e30f : 1e-30f;
    rows.push_back(wide);
    std::vector<float> last(size, 0.0f);
    last.back() = 3e-39f;  // a single subnormal, at the very end
    rows.push_back(last);
    std::vector<float> first(size, 0.0f);
    first.front() = 0.5f;
    rows.push_back(first);

    for (std::size_t r = 0; r < rows.size(); ++r) {
      const std::string label = "n = " + std::to_string(n) + ", row " + std::to_string(r);
      Sampler now(with_temperature(1.0f, seed));
      legacy::Sampler then(with_temperature(1.0f, seed));
      ++seed;
      for (int draw = 0; draw < 64; ++draw) {
        const std::int32_t x = now.sample_from(rows[r]);
        const std::int32_t y = then.sample_from(rows[r]);
        m.check(x == y, label, std::to_string(x) + " vs " + std::to_string(y));
      }
      m.check(now.uniform() == then.uniform(), label, "the RNGs drifted apart");
    }

    // A bad weight in the first, a middle and the last block: the same
    // message, and no RNG output taken.
    for (const std::size_t at : {std::size_t{0}, size / 2, size - 1}) {
      for (const float bad : {-0.5f, kNaN, kInf, -kInf}) {
        std::vector<float> w = plain;
        w[at] = bad;
        Sampler now(with_temperature(1.0f, seed));
        legacy::Sampler then(with_temperature(1.0f, seed));
        ++seed;
        const std::string label =
            "n = " + std::to_string(n) + ", bad weight at " + std::to_string(at);
        const std::string a = message_of<std::invalid_argument>([&] { now.sample_from(w); });
        const std::string b = message_of<std::invalid_argument>([&] { then.sample_from(w); });
        m.check(a == b && a.find("Sampler::sample_from: weight") == 0, label,
                "'" + a + "' vs '" + b + "'");
        m.check(now.uniform() == then.uniform(), label, "an error moved the RNG");
      }
    }
    const std::vector<float> zeros(size, 0.0f);
    Sampler now(with_temperature(1.0f, seed));
    legacy::Sampler then(with_temperature(1.0f, seed));
    m.check(message_of<std::invalid_argument>([&] { now.sample_from(zeros); }) ==
                message_of<std::invalid_argument>([&] { then.sample_from(zeros); }),
            "n = " + std::to_string(n), "zero weights: another message");
    m.check(now.uniform() == then.uniform(), "n = " + std::to_string(n), "zeros moved the RNG");
  }
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " mismatches, first: " << m.first);
}

TEST_CASE("detail::Walk ends every walk where a walk from the first term ends") {
  // Against the plain walk, for every target that can matter: running sums
  // themselves, every mark included, the doubles on either side of them, 0,
  // and random ones. Zeros make running sums tie, and a run of zeros longer
  // than a block makes marks tie.
  for (const std::int64_t n : {0, 1, 63, 64, 65, 127, 128, 129, 1000, 4096, 4097, 49152}) {
    const auto size = static_cast<std::size_t>(n);
    std::vector<float> w = random_row(std::max<std::int64_t>(n, 1), 77);
    w.resize(size);
    for (std::size_t i = 0; i < size; ++i) w[i] = i % 5 == 0 ? 0.0f : std::abs(w[i]);
    const std::size_t stride = std::max(detail::Walk::kMinStride,
                                        (size + detail::Walk::kMaxMarks - 1) /
                                            detail::Walk::kMaxMarks);
    if (size >= 4 * stride) {
      std::fill(w.begin() + static_cast<std::ptrdiff_t>(stride + stride / 2),
                w.begin() + static_cast<std::ptrdiff_t>(3 * stride + 1), 0.0f);
    }

    std::vector<double> running(size);
    double plain_total = 0.0;
    for (std::size_t i = 0; i < size; ++i) running[i] = plain_total += w[i];
    const auto plain_find = [&](double target) {
      for (std::size_t i = 0; i < size; ++i) {
        if (target < running[i]) return i;
      }
      return size;
    };

    detail::Walk walk(size);
    std::size_t calls = 0;
    bool in_order = true;
    const double total = walk.sum([&](std::size_t i) {
      in_order = in_order && i == calls++;  // once each, in order
      return w[i];
    });
    CAPTURE(n);
    CHECK(in_order);
    CHECK(calls == size);
    CHECK(total == plain_total);
    CHECK(walk.size() == size);

    std::vector<double> targets{0.0, -0.0, total, std::nextafter(total, 0.0)};
    const std::size_t step = std::max<std::size_t>(1, size / 400);
    for (std::size_t i = 0; i < size; ++i) {
      if (i % step != 0 && (i + 1) % stride != 0) continue;  // (i + 1) % stride: a mark
      targets.push_back(running[i]);
      targets.push_back(std::nextafter(running[i], -1.0));
      targets.push_back(std::nextafter(running[i], 2.0 * total + 1.0));
    }
    std::mt19937_64 engine(5);
    for (int i = 0; i < 400; ++i) targets.push_back(legacy::uniform01(engine) * total);
    std::int64_t wrong = 0;
    for (const double target : targets) {
      if (walk.find(target, [&](std::size_t j) { return w[j]; }) != plain_find(target)) ++wrong;
    }
    CHECK(wrong == 0);
  }
}

TEST_CASE("fast paths: sample_row() is sample() on a copy of the row") {
  Mismatches m;
  for_each_fast_path_case([&](const std::string& label, const std::vector<float>& row,
                              std::span<const std::int32_t> history, const SamplingParams& p) {
    Sampler now(p);
    legacy::Sampler then(p);
    std::vector<float> scratch;
    for (int draw = 0; draw < 2; ++draw) {
      const std::int32_t a = detail::sample_row(now, row, history, scratch);
      const std::int32_t b = legacy_sample(then, row, history);
      m.check(a == b, label, std::to_string(a) + " vs " + std::to_string(b));
    }
    m.check(now.uniform() == then.uniform(), label, "the RNGs drifted apart");
  });
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " mismatches, first: " << m.first);

  // Greedy without a penalty reads the row only, and checks it as sample()
  // does.
  Sampler greedy(SamplingParams{});
  legacy::Sampler legacy_greedy(SamplingParams{});
  std::vector<float> scratch;
  const std::vector<float> empty;
  CHECK(message_of<std::invalid_argument>(
            [&] { detail::sample_row(greedy, empty, {}, scratch); }) ==
        message_of<std::invalid_argument>([&] { legacy_sample(legacy_greedy, empty, {}); }));
  const std::vector<float> row = random_row(100, 3);
  CHECK(detail::sample_row(greedy, row, {}, scratch) == first_argmax(row));
  CHECK(scratch.empty());
  // A penalty needs the copy, and checks the history as sample() does.
  SamplingParams penalized;
  penalized.repetition_penalty = 1.5f;
  Sampler with_penalty(penalized);
  legacy::Sampler legacy_penalty(penalized);
  const std::vector<std::int32_t> bad_history{3, 100};
  CHECK(message_of<std::out_of_range>(
            [&] { detail::sample_row(with_penalty, row, bad_history, scratch); }) ==
        message_of<std::out_of_range>([&] { legacy_sample(legacy_penalty, row, bad_history); }));
}

TEST_CASE("fast paths: RowDistribution is distribution(), then sample_from() of its row") {
  // prob(), before and after a draw; sample_from() of the row, and of the
  // row with one id at 0 (a one-hot draft's residual, as verify_draft_token
  // writes it); write(), before and after a draw: each against the legacy
  // distribution() and sample_from() of the same row, from the same seed.
  Mismatches m;
  for_each_fast_path_case([&](const std::string& label, const std::vector<float>& row,
                              std::span<const std::int32_t> history, const SamplingParams& p) {
    const std::size_t n = row.size();
    Sampler now(p);
    legacy::Sampler then(p);
    std::vector<float> expected(n);
    then.distribution(row, history, expected);
    const auto probs_match = [&](const detail::RowDistribution& dist, const char* when) {
      // prob() finds a dropped id in the kept list, so all of a large row
      // would be quadratic: every 7th id past 1000.
      const std::size_t stride = n <= 1000 ? 1 : 7;
      bool same = true;
      for (std::size_t id = 0; id < n; id += stride) {
        same = same && same_bits(dist.prob(static_cast<std::int32_t>(id)), expected[id]);
      }
      m.check(same, label, std::string("prob() ") + when);
    };

    // Draw, then write.
    std::vector<float> scratch(n);
    detail::RowDistribution dist(now, row, history, scratch);
    probs_match(dist, "before a draw");
    const std::int32_t a = dist.sample_from(now);
    const std::int32_t b = then.sample_from(expected);
    m.check(a == b, label, "draw " + std::to_string(a) + " vs " + std::to_string(b));
    probs_match(dist, "after a draw");
    const std::int32_t again = dist.sample_from(now);
    m.check(again == then.sample_from(expected), label, "a second draw from one row");
    dist.write();
    m.check(same_bits(scratch, expected), label, "write() after a draw");

    // Write, then draw.
    std::vector<float> written(n);
    detail::RowDistribution first_write(now, row, history, written);
    first_write.write();
    m.check(same_bits(written, expected), label, "write() before a draw");
    m.check(first_write.sample_from(now) == then.sample_from(expected), label,
            "a draw after write()");

    // One id left out: the most likely one, which can leave no mass, and
    // two others.
    const auto best = static_cast<std::int32_t>(
        std::max_element(expected.begin(), expected.end()) - expected.begin());
    for (const std::int32_t skip :
         {best, static_cast<std::int32_t>(n / 2), static_cast<std::int32_t>(n - 1)}) {
      std::vector<float> residual = expected;
      residual[static_cast<std::size_t>(skip)] = 0.0f;
      const bool any =
          std::any_of(residual.begin(), residual.end(), [](float v) { return v > 0.0f; });
      std::vector<float> fresh(n);
      detail::RowDistribution left_out(now, row, history, fresh);
      const std::int32_t x = left_out.sample_from(now, skip);
      const std::int32_t y = any ? then.sample_from(residual) : -1;
      m.check(x == y, label,
              "skip " + std::to_string(skip) + ": " + std::to_string(x) + " vs " +
                  std::to_string(y));
      if (x < 0) {
        m.check(left_out.sample_from(now) == then.sample_from(expected), label,
                "the whole row after an empty residual");
      }
    }
    m.check(now.uniform() == then.uniform(), label, "the RNGs drifted apart");
  });
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " mismatches, first: " << m.first);
}

TEST_CASE("fast paths: a [49152] row, the real vocabulary, through every path") {
  // The matrix above at SmolLM2's vocabulary, where a walk has 64 blocks and
  // a large nucleus takes the bitmap sort: fewer params, the same checks.
  Mismatches m;
  std::vector<SamplingParams> configs;
  const auto add = [&](float temperature, std::int64_t top_k, float top_p, float penalty) {
    SamplingParams p;
    p.temperature = temperature;
    p.top_k = top_k;
    p.top_p = top_p;
    p.repetition_penalty = penalty;
    configs.push_back(p);
  };
  add(1.0f, 0, 1.0f, 1.0f);
  add(0.7f, 0, 1.0f, 1.3f);
  add(1.0f, 0, 0.95f, 1.0f);
  add(1.0f, 0, 0.999f, 1.0f);
  add(1.3f, 50, 1.0f, 1.0f);
  add(0.8f, 40, 0.9f, 1.2f);
  add(0.0f, 0, 1.0f, 1.0f);
  const std::vector<std::int32_t> history =
      random_ids(64, static_cast<std::int32_t>(kVocab), 31);
  const std::vector<std::pair<std::string, std::vector<float>>> rows{
      {"normal", random_row(kVocab, 32)}, {"tied", tied_row(kVocab, 33)}};
  std::uint64_t seed = 4000;
  for (const auto& [kind, row] : rows) {
    for (SamplingParams p : configs) {
      p.seed = seed++;
      const std::string label = kind + ", " + p.to_string();
      Sampler now(p);
      legacy::Sampler then(p);
      for (int draw = 0; draw < 3; ++draw) {
        m.check(sample_copy(now, row, history) == legacy_sample(then, row, history), label,
                "sample()");
      }
      std::vector<float> a(row.size());
      std::vector<float> b(row.size());
      now.distribution(row, history, a);
      then.distribution(row, history, b);
      m.check(same_bits(a, b), label, "distribution()");
      for (int draw = 0; draw < 3; ++draw) {
        m.check(now.sample_from(a) == then.sample_from(b), label, "sample_from()");
      }
      std::vector<float> scratch(row.size());
      detail::RowDistribution dist(now, row, history, scratch);
      const std::int32_t skip = legacy::argmax(b);
      m.check(same_bits(dist.prob(skip), b[static_cast<std::size_t>(skip)]), label, "prob()");
      std::vector<float> residual = b;
      residual[static_cast<std::size_t>(skip)] = 0.0f;
      const bool any =
          std::any_of(residual.begin(), residual.end(), [](float v) { return v > 0.0f; });
      m.check(dist.sample_from(now, skip) == (any ? then.sample_from(residual) : -1), label,
              "sample_from() leaving the best id out");
      m.check(dist.sample_from(now) == then.sample_from(b), label, "sample_from()");
      dist.write();
      m.check(same_bits(scratch, b), label, "write()");
      m.check(now.uniform() == then.uniform(), label, "the RNGs drifted apart");
    }
  }
  MESSAGE(m.checked << " comparisons");
  CHECK_MESSAGE(m.count == 0, m.count << " mismatches, first: " << m.first);
}
