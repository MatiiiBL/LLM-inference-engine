// NgramDraft — owned by the speculative-decoding workflow.
//
// Prompt lookup (speculative.h): the most recent earlier occurrence of the
// context's last n tokens, longest n first, and what followed it.
//
// A plain backward scan, O(N * n) per n. Against a forward pass that is
// nothing: a 2048-token context costs a few microseconds per proposal, and
// an index (a suffix automaton, or a hash of every n-gram) would have to be
// kept in step with rewinds for no measurable gain.

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "minillm/speculative.h"

namespace minillm {

NgramDraft::NgramDraft(std::int64_t max_ngram, std::int64_t min_ngram)
    : max_ngram_(max_ngram), min_ngram_(min_ngram) {
  if (min_ngram < 1 || min_ngram > max_ngram) {
    throw std::invalid_argument("NgramDraft: need 1 <= min_ngram <= max_ngram, got min_ngram " +
                                std::to_string(min_ngram) + ", max_ngram " +
                                std::to_string(max_ngram));
  }
}

std::int64_t NgramDraft::vocab_size() const { return 0; }

void NgramDraft::propose(std::span<const std::int32_t> context, std::int64_t max_tokens,
                         DraftProposal& out) {
  if (context.empty()) throw std::invalid_argument("NgramDraft::propose: context is empty");
  if (max_tokens < 1) {
    throw std::invalid_argument("NgramDraft::propose: max_tokens must be >= 1, got " +
                                std::to_string(max_tokens));
  }
  out.tokens.clear();
  out.probs.clear();  // deterministic: every q_i is one-hot
  out.forward_passes = 0;

  const auto size = static_cast<std::int64_t>(context.size());
  // n < size, so that an earlier occurrence can exist at all.
  for (std::int64_t n = std::min(max_ngram_, size - 1); n >= min_ngram_; --n) {
    const std::span<const std::int32_t> suffix = context.last(static_cast<std::size_t>(n));
    // Most recent first: i from size - n - 1 down to 0. The occurrence may
    // overlap the suffix itself, as in a run of one repeated token.
    for (std::int64_t i = size - n - 1; i >= 0; --i) {
      if (!std::equal(suffix.begin(), suffix.end(), context.begin() + i)) continue;
      // i + n < size, so at least one token follows the occurrence.
      const std::int64_t from = i + n;
      const std::int64_t to = std::min(from + max_tokens, size);
      out.tokens.assign(context.begin() + from, context.begin() + to);
      return;
    }
  }
}

void NgramDraft::reset() {}

}  // namespace minillm
