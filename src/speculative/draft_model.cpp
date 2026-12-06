// DraftModel — owned by the speculative-decoding workflow.
//
// A Model as the drafter (speculative.h). It keeps the ids whose keys and
// values the draft's cache holds. Each propose() rewinds to the longest
// common prefix of those and the new context — the rollback of whatever the
// target rejected — feeds the rest of the context in one forward(), then
// drafts token by token: q_i from Sampler::distribution of the draft's
// logits, d_i from Sampler::sample_from(q_i). Under greedy params d_i is
// sample()'s argmax and no distribution is written (one-hot). Both run fused
// (src/sampling/sampler_detail.h), with the same q_i and d_i from the same
// RNG outputs.
//
// The last draft token is never fed: nothing would read its logits. So after
// a fully accepted step the next context starts with two tokens the cache has
// not seen, d_k and the target's bonus, and after a rejection at depth i the
// cache holds i - 1 tokens the target kept plus one it did not, which the
// next feed overwrites.
//
// The draft's RNG is seeded with splitmix64(seed), not the seed itself.
// Callers hand the draft the decoder's own params (the CLI does), and the
// decoder seeds its RNG with that seed: two mt19937_64 streams seeded alike
// would make the first draft's index and the uniform that tests it the same
// output, and the rejection rule is exact only for a test independent of
// the draw it tests.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "../sampling/sampler_detail.h"
#include "minillm/model.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"

namespace minillm {
namespace {

[[noreturn]] void bad_argument(const std::string& message) {
  throw std::invalid_argument("DraftModel::propose: " + message);
}

/// `sampling` with its seed replaced by SplitMix64's output for that seed:
/// a stream unrelated to the one a Sampler seeded with `sampling.seed` draws.
SamplingParams draft_sampling(const SamplingParams& sampling) {
  SamplingParams p = sampling;
  std::uint64_t z = sampling.seed + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  p.seed = z ^ (z >> 31);
  return p;
}

}  // namespace

struct DraftModel::Impl {
  Impl(Model& draft_model, const SamplingParams& sampling)
      : model(&draft_model), sampler(draft_sampling(sampling)) {}

  Model* model;
  Sampler sampler;                   ///< the draft's own RNG, seeded with splitmix64(seed)
  std::vector<std::int32_t> cached;   ///< ids at positions [0, size) of the draft's cache
  std::vector<std::int32_t> history;  ///< context + the drafts so far: the penalty's history
  std::vector<float> scratch;         ///< greedy with a penalty: sample()'s scratch
};

DraftModel::DraftModel(Model& model, const SamplingParams& sampling)
    : impl_(std::make_unique<Impl>(model, sampling)) {}

DraftModel::~DraftModel() = default;
DraftModel::DraftModel(DraftModel&&) noexcept = default;
DraftModel& DraftModel::operator=(DraftModel&&) noexcept = default;

std::int64_t DraftModel::vocab_size() const { return impl_->model->config().vocab_size; }

void DraftModel::propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
                         DraftProposal& out) {
  Impl& s = *impl_;
  Model& model = *s.model;
  const std::int64_t vocab = model.config().vocab_size;
  const auto n = static_cast<std::int64_t>(context.size());
  const std::int64_t capacity = model.kv_cache().max_seq_len();

  // Every check before the cache or the RNG moves.
  if (context.empty()) bad_argument("context is empty");
  if (max_tokens < 1) bad_argument("max_tokens must be >= 1, got " + std::to_string(max_tokens));
  for (std::size_t t = 0; t < context.size(); ++t) {
    if (context[t] < 0 || context[t] >= vocab) {
      bad_argument("context id " + std::to_string(context[t]) + " at index " +
                   std::to_string(t) + " is outside the draft's vocabulary [0, " +
                   std::to_string(vocab) + ")");
    }
  }
  if (n > capacity) {
    bad_argument("a context of " + std::to_string(n) +
                 " tokens does not fit the draft model's KV cache of " +
                 std::to_string(capacity) + " positions");
  }

  // d_1 .. d_{k-1} are fed at positions n .. n + k - 2; d_k never is.
  const std::int64_t k = std::min(max_tokens, capacity - n + 1);

  // Rewind to what the cache and the context share, but always feed at least
  // the context's last token: its logits are where drafting starts.
  const std::int64_t held =
      std::min(static_cast<std::int64_t>(s.cached.size()), model.kv_cache().seq_len());
  std::int64_t lcp = 0;
  while (lcp < held && lcp < n - 1 &&
         s.cached[static_cast<std::size_t>(lcp)] == context[static_cast<std::size_t>(lcp)]) {
    ++lcp;
  }
  // forward() rewinds the cache to lcp itself. `cached` follows each pass
  // only once it has run, so it never claims keys the cache does not hold.
  std::span<const float> logits =
      model.forward(context.subspan(static_cast<std::size_t>(lcp)), lcp);
  s.cached.assign(context.begin(), context.end());
  std::int64_t passes = 1;

  const bool greedy = s.sampler.params().temperature <= 0.0f;
  s.history.assign(context.begin(), context.end());
  out.tokens.clear();
  out.probs.clear();
  if (!greedy) out.probs.resize(static_cast<std::size_t>(k * vocab));
  for (std::int64_t i = 0; i < k; ++i) {
    std::int32_t d = 0;
    if (greedy) {
      d = detail::sample_row(s.sampler, logits, s.history, s.scratch);
    } else {
      // distribution() into q, then sample_from(q), fused: the same q and the
      // same d from the same RNG output, without summing and walking q's
      // zeros.
      const std::span<float> q = std::span(out.probs).subspan(
          static_cast<std::size_t>(i * vocab), static_cast<std::size_t>(vocab));
      detail::RowDistribution dist(s.sampler, logits, s.history, q);
      d = dist.sample_from(s.sampler);
      dist.write();
    }
    out.tokens.push_back(d);
    s.history.push_back(d);
    if (i + 1 == k) break;
    logits = model.forward(std::span(&d, 1), n + i);
    s.cached.push_back(d);
    ++passes;
  }
  out.forward_passes = passes;
}

void DraftModel::reset() {
  impl_->cached.clear();
  impl_->model->reset();
  impl_->sampler.reset();
}

}  // namespace minillm
