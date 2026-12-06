// Speculative decoding — the rejection rule, the drafters and the decoder.
//
// Owned by the speculative-decoding workflow. What this suite has to prove
// (design/spec-decoding-and-paged-kv.md §4.1):
//
//   * Sampler::distribution is exactly what sample() draws from: one-hot at
//     sample()'s id wherever sample() takes no draw (greedy, NaN, +-inf),
//     and empirical frequencies of sample() within a fixed-seed chi-square
//     bound of it otherwise, for every stage combination.
//   * verify_draft_token returns a token distributed as p for any q: the
//     exact marginal min(p, q) + (1 - sum min(p, q)) * residual equals p, and
//     fixed-seed draws pass a chi-square test against p.
//   * NgramDraft proposes the documented continuation, longest n and most
//     recent occurrence first.
//   * DraftModel keeps its cache in step with rewinds, and reports the
//     distributions it drew from.
//   * Greedy: the decoder's ids equal plain greedy decoding's, id for id, for
//     every drafter and k (tiny model; SmolLM2 against the oracle's greedy
//     ids, with a Q8_0 draft and with NgramDraft).
//   * Sampling: the decoder's ids are distributed as plain sampling's — the
//     tiny model's exact sequence distribution, enumerated, against
//     fixed-seed speculative runs (chi-square), with a draft model that
//     disagrees with the target.
//   * Stopping, stats and the cache: eos and max_tokens as plain
//     generation, the target's cache rewound after every step.
//
// Until then, the cases below hold the header commit's contract: what is
// implemented already, and stubs that say they are not.

#include <doctest/doctest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "common/random.h"
#include "common/tiny_model.h"
#include "minillm/model.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"

using namespace minillm;
using namespace minillm::test;

TEST_CASE("SpeculativeParams: 1 <= num_draft <= kMaxForwardAllTokens - 1") {
  SpeculativeParams p;
  CHECK_NOTHROW(p.validate());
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
}

TEST_CASE("SpeculativeDecoder rejects a drafter with another vocabulary") {
  const ModelConfig cfg = tiny_config();
  Model target(cfg, random_weights(cfg, 1), 16);
  ModelConfig other = cfg;
  other.vocab_size = 41;
  Model wrong(other, random_weights(other, 2), 16);
  Model right(cfg, random_weights(cfg, 3), 16);

  DraftModel wrong_draft(wrong, SamplingParams{});
  CHECK_THROWS_AS(SpeculativeDecoder(target, wrong_draft, SamplingParams{}),
                  std::invalid_argument);
  DraftModel right_draft(right, SamplingParams{});
  CHECK_NOTHROW(SpeculativeDecoder(target, right_draft, SamplingParams{}));
  NgramDraft ngram;
  const SpeculativeDecoder decoder(target, ngram, SamplingParams{}, SpeculativeParams{6});
  CHECK(decoder.stats().accepted_per_step.size() == 7);
  CHECK(decoder.stats().tested_at.size() == 6);
  CHECK(decoder.stats().acceptance_rate() == 0.0);
  CHECK(decoder.stats().tokens_per_step() == 0.0);
}

TEST_CASE("header commit: the speculative stubs say they are not implemented") {
  const ModelConfig cfg = tiny_config();
  Model target(cfg, random_weights(cfg), 16);
  NgramDraft ngram;
  SpeculativeDecoder decoder(target, ngram, SamplingParams{});
  const std::vector<std::int32_t> prompt = random_ids(4, 40, 1);
  CHECK_THROWS_AS(decoder.generate(prompt, 4, -1), std::logic_error);
  DraftProposal out;
  CHECK_THROWS_AS(ngram.propose(prompt, 4, out), std::logic_error);
  Sampler sampler(SamplingParams{});
  std::vector<float> probs(40);
  CHECK_THROWS_AS(sampler.distribution(probs, {}, probs), std::logic_error);
}
