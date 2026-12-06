// minillm — speculative.h
//
// Speculative decoding (Leviathan, Kalman & Matias, "Fast Inference from
// Transformers via Speculative Decoding", ICML 2023; Chen et al.,
// "Accelerating Large Language Model Decoding with Speculative Sampling",
// 2023). A cheap drafter proposes k tokens; the target model scores all of
// them in one forward_all() pass, and a rejection rule keeps a prefix of the
// proposal plus one token of its own. Decode is bound by reading the weights,
// and one pass over k + 1 tokens reads them once, so every accepted draft
// token is a target pass saved.
//
// The rule makes the output distributed EXACTLY as plain sampling from the
// target, token by token, whatever the drafter proposes: a bad drafter costs
// speed, never quality. Under greedy decoding every id is the argmax of the
// target's logits as the verification pass computes them: plain greedy
// decoding's id, except at a near-tie (about 1e-4) that the pass's
// reassociation can flip (SpeculativeDecoder, Guarantees).
//
// Two drafters:
//   DraftModel  any Model with the target's tokenizer, e.g. a Q8_0 copy of
//               the target, or SmolLM2-135M drafting for SmolLM2-360M
//   NgramDraft  prompt lookup: no model, copies what followed an earlier
//               occurrence of the context's last n tokens
//
// THIS HEADER IS FROZEN. See docs/ARCHITECTURE.md.

#ifndef MINILLM_SPECULATIVE_H
#define MINILLM_SPECULATIVE_H

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "minillm/model.h"
#include "minillm/sampler.h"

namespace minillm {

// ---------------------------------------------------------------------------
// The rejection rule
// ---------------------------------------------------------------------------

/// What verifying one draft token decided.
struct TokenVerdict {
  bool accepted = false;
  /// The draft token if accepted; otherwise the replacement drawn from the
  /// residual distribution.
  std::int32_t token = -1;
};

/// Speculative sampling's test of one draft token d, drawn from q, against
/// the target's distribution p (Leviathan et al., Algorithm 1):
///
///   accept d with probability min(1, p(d) / q(d)), tested as
///       u * q(d) < p(d)  with u = sampler.uniform()
///   otherwise draw the replacement from norm(max(p - q, 0)) with
///       sampler.sample_from()
///
/// The token returned (d if accepted, else the replacement) is distributed
/// exactly as p, for any q with q(d) > 0: P(d accepted and = x) is
/// min(q(x), p(x)), and the residual supplies the missing p(x) - min(q(x),
/// p(x)) in proportion. If the residual has no mass — possible only through
/// rounding, with p and q equal to float precision — the replacement is
/// drawn from p.
///
///   p         [vocab] the target's distribution (Sampler::distribution)
///   q         [vocab] the draft's, or empty for a deterministic drafter,
///             which means one-hot at d
///   d         the draft token, in [0, vocab) with q(d) > 0
///   residual  [vocab] scratch, overwritten
///
/// Consumes one uniform(), plus one sample_from() draw on rejection. Throws
/// std::invalid_argument if p is empty, q is neither empty nor p's size,
/// residual is not p's size, d is out of range, or q(d) <= 0.
TokenVerdict verify_draft_token(std::span<const float> p, std::span<const float> q,
                                std::int32_t d, Sampler& sampler, std::span<float> residual);

// ---------------------------------------------------------------------------
// Drafters
// ---------------------------------------------------------------------------

/// What a drafter proposes for one step.
struct DraftProposal {
  /// d_1 .. d_k, k <= the max_tokens asked for; may be empty.
  std::vector<std::int32_t> tokens;
  /// q_1 .. q_k, row-major [k * vocab_size]: row i is the distribution
  /// tokens[i] was drawn from, given the context and tokens[0, i). Empty
  /// when the drafter is deterministic: every q_i is then one-hot at
  /// tokens[i].
  std::vector<float> probs;
  /// Forward passes the drafter ran to make this proposal (0 for NgramDraft).
  std::int64_t forward_passes = 0;
};

/// A source of draft tokens. Proposals can come from anything — the
/// rejection rule keeps the output exact — as long as each token really was
/// drawn from the distribution reported with it, with randomness independent
/// of the decoder's RNG.
class DraftSource {
 public:
  virtual ~DraftSource() = default;

  /// The vocabulary proposals index, or 0 if the drafter only copies ids from
  /// the context and so fits any vocabulary (NgramDraft). SpeculativeDecoder
  /// rejects a non-zero size other than its target's.
  virtual std::int64_t vocab_size() const = 0;

  /// Proposes up to max_tokens (>= 1) tokens to follow `context`: the prompt
  /// plus every token generated so far, never empty. Overwrites `out`
  /// (reusing its capacity). Successive calls may present a context that
  /// rewinds what an earlier call proposed — that is how rejected tokens
  /// are rolled back — so a stateful drafter must resynchronize from
  /// `context` alone. Throws std::invalid_argument if context is empty or
  /// max_tokens < 1.
  virtual void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
                       DraftProposal& out) = 0;

  /// Forgets per-sequence state and re-seeds any RNG, so the next propose()
  /// behaves as on a fresh drafter.
  virtual void reset() = 0;
};

/// A Model as the drafter: smaller, or quantized (a Q8_0 copy of the target
/// shares its vocabulary by construction), run token by token.
///
/// The draft keeps its own KV cache in step with the context. Each propose()
/// finds the longest common prefix of the ids its cache holds and the new
/// context, rewinds the cache to it (the rollback of rejected drafts), and
/// feeds the rest of the context in one pass — the prompt on the first call,
/// one or two tokens after that. It then drafts k tokens with k - 1 more
/// single-token passes: q_i is Sampler::distribution of the draft's logits,
/// with history context + d_1 .. d_{i-1}, and d_i is drawn from it with
/// sample_from() on the draft's own RNG. Under greedy params d_i is the
/// argmax and probs stays empty (one-hot).
class DraftModel : public DraftSource {
 public:
  /// `model` must outlive the DraftModel, and nothing else may run passes on
  /// it meanwhile: its KV cache is the draft's state. `sampling` is the
  /// draft's, normally the decoder's own, seed included: the draft's RNG is
  /// seeded with splitmix64(sampling.seed), SplitMix64's output for that
  /// state, so it never draws the stream of a Sampler seeded with
  /// sampling.seed. Two streams seeded alike would test the first draft with
  /// the very output that drew it. Throws std::invalid_argument if sampling
  /// is invalid.
  DraftModel(Model& model, const SamplingParams& sampling);
  ~DraftModel() override;

  DraftModel(DraftModel&&) noexcept;
  DraftModel& operator=(DraftModel&&) noexcept;
  DraftModel(const DraftModel&) = delete;
  DraftModel& operator=(const DraftModel&) = delete;

  /// The draft model's vocab_size.
  std::int64_t vocab_size() const override;
  /// As DraftSource::propose. Proposes fewer than max_tokens only when the
  /// draft model's KV cache has no room for more; throws
  /// std::invalid_argument if the context alone does not fit it, or holds an
  /// id outside the vocabulary.
  void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
               DraftProposal& out) override;
  /// Forgets the cached context (rewinds the draft's cache to 0) and re-seeds
  /// the draft's RNG.
  void reset() override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Prompt-lookup drafting (Saxena, "Prompt Lookup Decoding", 2023; the
/// n-gram drafter of vLLM and transformers' prompt_lookup_num_tokens): finds
/// the context's last n tokens earlier in the context and proposes what
/// followed them there. No model and no randomness, so proposals are one-hot
/// (probs stays empty) and cost no forward pass. It pays off on output that
/// copies its context — code edits, summaries, extraction, repetition — and
/// elsewhere proposes nothing, which makes a step a plain decode step.
class NgramDraft : public DraftSource {
 public:
  /// Tries n = max_ngram, max_ngram - 1, ..., min_ngram, longest first.
  /// Throws std::invalid_argument unless 1 <= min_ngram <= max_ngram.
  explicit NgramDraft(std::int64_t max_ngram = 3, std::int64_t min_ngram = 1);

  /// 0: proposals are ids taken from the context.
  std::int64_t vocab_size() const override;
  /// For the largest n in [min_ngram, max_ngram] with n < context.size()
  /// such that the last n tokens, context[size - n, size), also occur
  /// starting at some i < size - n: takes the largest such i (the most
  /// recent occurrence) and proposes context[i + n, min(i + n + max_tokens,
  /// size)). Without a match, proposes nothing.
  void propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
               DraftProposal& out) override;
  /// Nothing to forget: proposals depend on the context alone.
  void reset() override;

  std::int64_t max_ngram() const { return max_ngram_; }
  std::int64_t min_ngram() const { return min_ngram_; }

 private:
  std::int64_t max_ngram_;
  std::int64_t min_ngram_;
};

// ---------------------------------------------------------------------------
// The decoder
// ---------------------------------------------------------------------------

struct SpeculativeParams {
  /// Draft tokens per step, k. The target verifies k + 1 positions in one
  /// forward_all() pass, so 1 <= k <= Model::kMaxForwardAllTokens - 1.
  std::int64_t num_draft = 4;

  /// Throws std::invalid_argument if num_draft is out of that range.
  void validate() const;
  std::string to_string() const;
};

/// Counters over every generate() call since construction or the last
/// reset().
struct SpeculativeStats {
  std::int64_t steps = 0;          ///< speculative steps: one verification pass each
  std::int64_t target_passes = 0;  ///< every target forward call: prefills and steps
  std::int64_t draft_passes = 0;   ///< every drafter forward call (0 for NgramDraft)
  std::int64_t generated = 0;      ///< ids returned, a stopping eos excluded
  std::int64_t proposed = 0;       ///< draft tokens proposed
  std::int64_t accepted = 0;       ///< draft tokens accepted
  /// accepted_per_step[j]: steps that accepted exactly j draft tokens, for j
  /// in [0, num_draft].
  std::vector<std::int64_t> accepted_per_step;
  /// tested_at[i]: steps in which draft token i (0-based) was tested, i.e.
  /// proposed with every earlier one accepted; accepted_at[i]: steps in which
  /// it was accepted. accepted_at[i] / tested_at[i] estimates the acceptance
  /// rate at depth i. Both [num_draft].
  std::vector<std::int64_t> tested_at;
  std::vector<std::int64_t> accepted_at;

  /// accepted / proposed; 0 if nothing was proposed.
  double acceptance_rate() const;
  /// generated / steps, tokens per verification pass; 0 without steps. Plain
  /// decoding makes 1.
  double tokens_per_step() const;
};

/// What generate() produced.
struct SpeculativeGeneration {
  std::vector<std::int32_t> ids;  ///< every id generated, minus a terminating eos
  bool stopped_at_eos = false;
};

/// Speculative decoding of one sequence at a time with the target's own KV
/// cache.
///
/// State between steps: the context x[0, N) is the prompt plus everything
/// generated so far, and the target's cache holds positions [0, N - 1),
/// every token but the last. One step:
///
///   1. k' = min(num_draft, ids still wanted - 1, room left in the cache);
///      draft.propose(x, k') -> d_1 .. d_k' (k' may shrink, even to 0), with
///      distributions q_1 .. q_k'
///   2. rows = target.forward_all([x[N-1], d_1 .. d_k'], N - 1): row i
///      scores position N + i; p_{i+1} = sampler.distribution(row i,
///      history x + d_1 .. d_i)
///   3. for i = 1 .. k': verify_draft_token(p_i, q_i, d_i); at the first
///      rejection keep its replacement and stop
///   4. if all k' were accepted, draw a bonus token from p_{k'+1}
///   5. rewind the target's cache to N + j, j the number accepted: the
///      positions of rejected drafts are dropped
///
/// so a step emits j + 1 tokens for one target pass. Under greedy params
/// step 3 accepts d_i iff it is p_i's argmax, the replacement and the bonus
/// are argmaxes, and no RNG is used.
///
/// Guarantees:
///   * Sampling: the ids are distributed exactly as Sampler::sample, one
///     token at a time, would produce them (Leviathan et al., Theorem 1),
///     whatever the drafter. The same seed does not give the same ids as a
///     plain run: the RNG is consumed differently.
///   * Greedy: every id is the argmax of the target's logits for its
///     position as forward_all() computes them, so the ids are plain greedy
///     decoding's, id for id, wherever forward_all() agrees with forward()
///     on the argmax.
///
/// RNG use per step, for reproducibility: the decoder's own Sampler, seeded
/// from `sampling.seed`, supplies one uniform per draft token tested, plus
/// one sample_from() for the replacement or the bonus. The drafter has its
/// own RNG, which must not be seeded alike (DraftModel derives its seed).
class SpeculativeDecoder {
 public:
  /// `target` and `draft` must outlive the decoder; generate() runs passes on
  /// the target's own KV cache. Throws std::invalid_argument if sampling or
  /// params is invalid, or draft.vocab_size() is neither 0 nor the target's.
  SpeculativeDecoder(Model& target, DraftSource& draft, const SamplingParams& sampling,
                     const SpeculativeParams& params = {});
  ~SpeculativeDecoder();

  SpeculativeDecoder(SpeculativeDecoder&&) noexcept;
  SpeculativeDecoder& operator=(SpeculativeDecoder&&) noexcept;
  SpeculativeDecoder(const SpeculativeDecoder&) = delete;
  SpeculativeDecoder& operator=(const SpeculativeDecoder&) = delete;

  /// Generates up to max_tokens ids after `prompt`, with the stopping rules
  /// of plain generation (src/cli/generate.h): stops after max_tokens ids or
  /// as soon as eos_id is drawn, and the eos is neither passed to on_token
  /// nor returned; eos_id < 0 never stops early. on_token(id) runs for each
  /// id in order, as soon as its step has decided it.
  ///
  /// Starts from an empty target cache: prefills prompt[0, N - 1) (nothing
  /// for a one-token prompt), and the first step feeds the prompt's last
  /// token with the first drafts. The target's max_seq_len must hold
  /// prompt.size() + max_tokens positions, as for plain generation;
  /// verification never writes past position prompt.size() + max_tokens - 2.
  ///
  /// Throws std::invalid_argument if prompt is empty or holds an id outside
  /// the target's vocabulary, if max_tokens < 0, or if prompt.size() +
  /// max_tokens exceeds the target's max_seq_len, before any pass; and
  /// std::invalid_argument if the drafter breaks its contract (more tokens
  /// than asked for, an id out of range, probs of the wrong size).
  SpeculativeGeneration generate(std::span<const std::int32_t> prompt, std::int64_t max_tokens,
                                 std::int32_t eos_id,
                                 const std::function<void(std::int32_t)>& on_token = {});

  const SpeculativeStats& stats() const;
  /// Clears the stats, re-seeds the decoder's RNG and resets the drafter.
  void reset();

  const SamplingParams& sampling() const;
  const SpeculativeParams& params() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace minillm

#endif  // MINILLM_SPECULATIVE_H
