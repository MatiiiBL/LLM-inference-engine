// NgramDraft — owned by the speculative-decoding workflow.
//
// Prompt lookup (speculative.h): the most recent earlier occurrence of the
// context's last n tokens, longest n first, and what followed it.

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

void NgramDraft::propose(std::span<const std::int32_t>, std::int64_t, DraftProposal&) {
  throw std::logic_error("not implemented: NgramDraft::propose (speculative workflow)");
}

void NgramDraft::reset() {}

}  // namespace minillm
