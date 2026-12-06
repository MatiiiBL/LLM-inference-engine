// SpeculativeDecoder and the rejection rule — owned by the
// speculative-decoding workflow.
//
// speculative.h documents the step; design/spec-decoding-and-paged-kv.md §2
// has the argument for why it is exact and the plan for the tests.
//
// Everything a step decides comes from two Sampler calls on the target's
// rows: distribution() for p_i, the very distribution plain sampling draws
// from, and the draws verify_draft_token() and sample_from() make on the
// decoder's RNG. Greedy params skip both: p_i is one-hot at sample()'s
// argmax, so a draft is accepted iff it is that argmax, which sample() itself
// computes without touching the RNG.
//
// The decoder makes those calls fused (src/sampling/sampler_detail.h), with
// the same results from the same RNG outputs: a greedy row with no penalty
// is not copied before its argmax; a bonus or replacement draw sums and
// walks only the ids p keeps, never p's zeros; a draft's test reads p at the
// draft alone, and p is normalized at every id only when a draw needs it.
// verify_draft_token() itself takes the residual's sum as it writes it,
// where sample_from() would sum it again. tests/speculative compares the
// decoder, DraftModel and verify_draft_token() draw for draw with a copy of
// the unfused code (tests/common/legacy_sampler.h).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../sampling/sampler_detail.h"
#include "minillm/model.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"

namespace minillm {
namespace {

[[noreturn]] void bad_argument(const std::string& message) {
  throw std::invalid_argument("SpeculativeDecoder: " + message);
}

/// verify_draft_token's replacement for a rejected draft at `at`: a draw
/// from the residual max(p - q, 0), written to `residual`, or from p if the
/// residual has no mass. The residual's sum is taken as it is written, in id
/// order as sample_from() takes it, so the draw needs no second pass; a
/// residual sample_from() would reject goes to sample_from(), which throws
/// what it always threw, before drawing.
std::int32_t replacement(std::span<const float> p, std::span<const float> q, std::size_t at,
                         Sampler& sampler, std::span<float> residual) {
  bool any = false;
  bool valid = p.size() <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  detail::Walk walk(p.size());
  const double total = walk.sum([&](std::size_t i) {
    const float q_i = q.empty() ? (i == at ? 1.0f : 0.0f) : q[i];
    const float r = std::max(p[i] - q_i, 0.0f);
    residual[i] = r;
    any = any || r > 0.0f;
    valid = valid && r >= 0.0f && !std::isinf(r);  // what sample_from() accepts
    return r;
  });
  // With p and q both distributions, p(d) < q(d) leaves mass somewhere else.
  // Only rounding can leave none, p and q then equal to float precision, and
  // a draw from p is what the residual would have been.
  if (!any) return sampler.sample_from(p);
  if (!valid) return sampler.sample_from(residual);
  return detail::draw(sampler, residual, total, walk);
}

}  // namespace

// ---------------------------------------------------------------------------
// Params and stats
// ---------------------------------------------------------------------------

void SpeculativeParams::validate() const {
  if (num_draft < 1 || num_draft > Model::kMaxForwardAllTokens - 1) {
    throw std::invalid_argument("SpeculativeParams: num_draft must be in [1, " +
                                std::to_string(Model::kMaxForwardAllTokens - 1) + "], got " +
                                std::to_string(num_draft));
  }
}

std::string SpeculativeParams::to_string() const {
  return "num_draft=" + std::to_string(num_draft);
}

double SpeculativeStats::acceptance_rate() const {
  if (proposed == 0) return 0.0;
  return static_cast<double>(accepted) / static_cast<double>(proposed);
}

double SpeculativeStats::tokens_per_step() const {
  if (steps == 0) return 0.0;
  return static_cast<double>(generated) / static_cast<double>(steps);
}

// ---------------------------------------------------------------------------
// The rejection rule
// ---------------------------------------------------------------------------

TokenVerdict verify_draft_token(std::span<const float> p, std::span<const float> q,
                                std::int32_t d, Sampler& sampler, std::span<float> residual) {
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
  // Negated comparison so that NaN is rejected too.
  if (!(q_d > 0.0f)) {
    fail("q(" + std::to_string(d) + ") = " + std::to_string(q_d) +
         ", but the draft token must have been possible under q");
  }

  // Accept with probability min(1, p(d) / q(d)), with no division: u < 1, so
  // p(d) >= q(d) always passes.
  if (sampler.uniform() * static_cast<double>(q_d) < static_cast<double>(p[at])) {
    return {true, d};
  }

  // Rejected: the replacement comes from max(p - q, 0), renormalized by
  // sample_from(). One-hot q is 1 at d and 0 elsewhere.
  return {false, replacement(p, q, at, sampler, residual)};
}

// ---------------------------------------------------------------------------
// The decoder
// ---------------------------------------------------------------------------

struct SpeculativeDecoder::Impl {
  Impl(Model& target_model, DraftSource& draft_source, const SamplingParams& sampling_params,
       const SpeculativeParams& speculative_params)
      : target(&target_model),
        draft(&draft_source),
        sampling(sampling_params),
        params(speculative_params),
        sampler(sampling_params) {
    clear_stats();
  }

  /// Zero counters, with the per-depth vectors sized for params.num_draft.
  void clear_stats() {
    stats = SpeculativeStats{};
    const auto k = static_cast<std::size_t>(params.num_draft);
    stats.accepted_per_step.assign(k + 1, 0);
    stats.tested_at.assign(k, 0);
    stats.accepted_at.assign(k, 0);
  }

  /// The target's choice from `row` for the position after `history`: under
  /// greedy params sample()'s argmax, with no RNG (and no copy of the row
  /// without a penalty); otherwise one sample_from() draw from p, the
  /// distribution() of the row.
  std::int32_t choose(std::span<const float> row, std::span<const std::int32_t> history) {
    if (greedy()) return detail::sample_row(sampler, row, history, scratch);
    return detail::RowDistribution(sampler, row, history, p).sample_from(sampler);
  }

  /// Decides draft token `d` against `row`: accepted, or rejected with the
  /// target's replacement. `q` is the draft's distribution, or empty.
  ///
  /// verify_draft_token(p, q, d) with p the distribution() of the row, the
  /// same verdict from the same RNG outputs. check_proposal() has made every
  /// argument but q(d) valid: q is empty or p's size, d is in the
  /// vocabulary. The test reads p at d only, so p is normalized at every id
  /// only on a rejection, and a one-hot draft's replacement is drawn from p
  /// with d left out, which is its residual, without writing either down.
  TokenVerdict verify(std::span<const float> row, std::span<const float> q, std::int32_t d,
                      std::span<const std::int32_t> history) {
    if (greedy()) {
      // p is one-hot at the argmax: d is accepted iff it is the argmax, and
      // the residual max(p - q, 0) is one-hot there too.
      const std::int32_t best = choose(row, history);
      return {best == d, best};
    }
    detail::RowDistribution dist(sampler, row, history, p);
    const auto at = static_cast<std::size_t>(d);
    const float q_d = q.empty() ? 1.0f : q[at];
    // Negated comparison so that NaN is caught too: verify_draft_token
    // rejects the draft with its own message.
    if (!(q_d > 0.0f)) {
      dist.write();
      return verify_draft_token(p, q, d, sampler, residual);
    }
    if (sampler.uniform() * static_cast<double>(q_d) < static_cast<double>(dist.prob(d))) {
      return {true, d};
    }
    if (q.empty()) {
      // max(p - one-hot(d), 0) is p with p(d) = 0, exactly: p(d) <= 1.
      std::int32_t id = dist.sample_from(sampler, d);
      if (id < 0) id = dist.sample_from(sampler);  // no residual mass: p itself
      return {false, id};
    }
    dist.write();
    return {false, replacement(p, q, at, sampler, residual)};
  }

  bool greedy() const { return sampling.temperature <= 0.0f; }

  /// Throws if the drafter broke DraftSource's contract.
  void check_proposal(std::int64_t asked, std::int64_t vocab) const {
    const auto bad = [](const std::string& message) {
      bad_argument("generate: the drafter broke its contract: " + message);
    };
    const auto k = static_cast<std::int64_t>(proposal.tokens.size());
    if (k > asked) {
      bad("it proposed " + std::to_string(k) + " tokens, more than the " + std::to_string(asked) +
          " asked for");
    }
    for (std::size_t i = 0; i < proposal.tokens.size(); ++i) {
      if (proposal.tokens[i] < 0 || proposal.tokens[i] >= vocab) {
        bad("token " + std::to_string(i) + " is id " + std::to_string(proposal.tokens[i]) +
            ", outside the target's vocabulary [0, " + std::to_string(vocab) + ")");
      }
    }
    if (!proposal.probs.empty() &&
        proposal.probs.size() != static_cast<std::size_t>(k * vocab)) {
      bad("probs has " + std::to_string(proposal.probs.size()) + " entries for " +
          std::to_string(k) + " tokens of a vocabulary of " + std::to_string(vocab) +
          "; it must be empty or [k * vocab]");
    }
  }

  Model* target;
  DraftSource* draft;
  SamplingParams sampling;
  SpeculativeParams params;
  Sampler sampler;  ///< the decoder's RNG: acceptance tests, replacements, bonuses
  SpeculativeStats stats;

  // Scratch, kept between steps and calls for its capacity.
  std::vector<std::int32_t> context;  ///< x: the prompt and every id generated
  DraftProposal proposal;
  std::vector<std::int32_t> verify_tokens;  ///< [x[N-1], d_1 .. d_k]
  std::vector<float> p;                     ///< [vocab] the target's distribution, or its stages
  std::vector<float> residual;              ///< [vocab] verify_draft_token's scratch
  std::vector<float> scratch;               ///< [vocab] greedy with a penalty: sample()'s scratch
};

SpeculativeDecoder::SpeculativeDecoder(Model& target, DraftSource& draft,
                                       const SamplingParams& sampling,
                                       const SpeculativeParams& params) {
  sampling.validate();
  params.validate();
  const std::int64_t draft_vocab = draft.vocab_size();
  const std::int64_t target_vocab = target.config().vocab_size;
  if (draft_vocab != 0 && draft_vocab != target_vocab) {
    bad_argument("the drafter's vocabulary has " + std::to_string(draft_vocab) +
                 " ids and the target's " + std::to_string(target_vocab) +
                 "; a drafter must share the target's tokenizer");
  }
  impl_ = std::make_unique<Impl>(target, draft, sampling, params);
}

SpeculativeDecoder::~SpeculativeDecoder() = default;
SpeculativeDecoder::SpeculativeDecoder(SpeculativeDecoder&&) noexcept = default;
SpeculativeDecoder& SpeculativeDecoder::operator=(SpeculativeDecoder&&) noexcept = default;

SpeculativeGeneration SpeculativeDecoder::generate(
    std::span<const std::int32_t> prompt, std::int64_t max_tokens, std::int32_t eos_id,
    const std::function<void(std::int32_t)>& on_token) {
  Impl& s = *impl_;
  Model& target = *s.target;
  const std::int64_t vocab = target.config().vocab_size;
  const std::int64_t capacity = target.kv_cache().max_seq_len();
  const auto n_prompt = static_cast<std::int64_t>(prompt.size());

  // Every check before the first pass.
  if (prompt.empty()) bad_argument("generate: prompt is empty");
  for (std::size_t t = 0; t < prompt.size(); ++t) {
    if (prompt[t] < 0 || prompt[t] >= vocab) {
      bad_argument("generate: prompt id " + std::to_string(prompt[t]) + " at index " +
                   std::to_string(t) + " is outside the target's vocabulary [0, " +
                   std::to_string(vocab) + ")");
    }
  }
  if (max_tokens < 0) {
    bad_argument("generate: max_tokens must be >= 0, got " + std::to_string(max_tokens));
  }
  if (n_prompt > capacity || max_tokens > capacity - n_prompt) {
    bad_argument("generate: a prompt of " + std::to_string(n_prompt) + " tokens plus " +
                 std::to_string(max_tokens) + " new ones exceeds the target's KV cache of " +
                 std::to_string(capacity) + " positions");
  }

  SpeculativeGeneration gen;
  if (max_tokens == 0) return gen;

  // State between steps: the context x[0, N) and a cache holding [0, N - 1).
  s.context.assign(prompt.begin(), prompt.end());
  target.reset();
  if (n_prompt > 1) {
    target.forward(prompt.first(static_cast<std::size_t>(n_prompt - 1)), 0);
    ++s.stats.target_passes;
  }
  s.p.resize(static_cast<std::size_t>(vocab));
  s.residual.resize(static_cast<std::size_t>(vocab));

  bool done = false;
  // Emits one id, as plain generation would: an eos ends the run unseen.
  const auto emit = [&](std::int32_t id) {
    if (id == eos_id) {
      gen.stopped_at_eos = true;
      done = true;
      return;
    }
    gen.ids.push_back(id);
    s.context.push_back(id);
    ++s.stats.generated;
    if (on_token) on_token(id);
    done = static_cast<std::int64_t>(gen.ids.size()) == max_tokens;
  };

  while (!done) {
    const auto n = static_cast<std::int64_t>(s.context.size());
    const std::int64_t wanted = max_tokens - static_cast<std::int64_t>(gen.ids.size());

    // 1. Draft at most wanted - 1, so that the step's own token fits too.
    const std::int64_t asked = std::min({s.params.num_draft, wanted - 1, capacity - n});
    s.proposal.tokens.clear();
    s.proposal.probs.clear();
    s.proposal.forward_passes = 0;
    if (asked > 0) {
      s.draft->propose(s.context, asked, s.proposal);
      s.stats.draft_passes += s.proposal.forward_passes;
      s.check_proposal(asked, vocab);
    }
    const auto k = static_cast<std::int64_t>(s.proposal.tokens.size());

    // 2. One verification pass: row i scores the position after d_i.
    s.verify_tokens.assign(1, s.context.back());
    s.verify_tokens.insert(s.verify_tokens.end(), s.proposal.tokens.begin(),
                           s.proposal.tokens.end());
    const std::span<const float> rows = target.forward_all(s.verify_tokens, n - 1);
    ++s.stats.target_passes;
    ++s.stats.steps;
    s.stats.proposed += k;

    // 3. Test the drafts in order; the first rejection supplies the step's
    // own token. Accepted ones join the context as they go, so row i's
    // history is x + d_1 .. d_i, as plain sampling's would be.
    std::int64_t accepted = 0;
    std::int32_t own = -1;
    const auto row = [&](std::int64_t i) {
      return rows.subspan(static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab));
    };
    for (std::int64_t i = 0; i < k && !done; ++i) {
      ++s.stats.tested_at[static_cast<std::size_t>(i)];
      const std::span<const float> q =
          s.proposal.probs.empty()
              ? std::span<const float>()
              : std::span<const float>(s.proposal.probs)
                    .subspan(static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab));
      const TokenVerdict verdict =
          s.verify(row(i), q, s.proposal.tokens[static_cast<std::size_t>(i)], s.context);
      if (!verdict.accepted) {
        own = verdict.token;
        break;
      }
      ++accepted;
      ++s.stats.accepted_at[static_cast<std::size_t>(i)];
      emit(verdict.token);
    }
    // 4. Every draft accepted: the bonus token, from the last row.
    if (!done && accepted == k) own = s.choose(row(k), s.context);

    s.stats.accepted += accepted;
    ++s.stats.accepted_per_step[static_cast<std::size_t>(accepted)];
    // 5. The cache holds x[N-1] and the accepted drafts; drop the rest. The
    // step's own token is the new last token, fed with the next drafts.
    target.kv_cache().set_seq_len(n + accepted);
    if (!done) emit(own);
  }
  return gen;
}

const SpeculativeStats& SpeculativeDecoder::stats() const { return impl_->stats; }

void SpeculativeDecoder::reset() {
  impl_->clear_stats();
  impl_->sampler.reset();
  impl_->draft->reset();
}

const SamplingParams& SpeculativeDecoder::sampling() const { return impl_->sampling; }

const SpeculativeParams& SpeculativeDecoder::params() const { return impl_->params; }

}  // namespace minillm
