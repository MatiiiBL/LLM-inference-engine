// minillm — src/sampling/sampler_detail.h
//
// Internal to minillm_sampling, minillm_speculative and their tests. Not part
// of the frozen API (include/minillm/sampler.h), and free to change with them.
//
// The speculative decoder and DraftModel used the sampler through its public
// calls alone: copy a row and sample() the copy under greedy params,
// distribution() then sample_from() to draw, distribution() then
// verify_draft_token() to test a draft. Composed that way, each call makes
// passes over the whole vocabulary that the next one repeats or throws away:
// a copy that sample() only reads, a row of zeros that sample_from() then
// checks, sums and walks past, every id normalized when the test reads one.
// What is here gives the same ids from the same RNG outputs, bit for bit,
// without those passes. tests/sampling and tests/speculative hold it to a
// verbatim copy of the composition it replaces (tests/common/legacy_sampler.h).

#ifndef MINILLM_SRC_SAMPLING_SAMPLER_DETAIL_H
#define MINILLM_SRC_SAMPLING_SAMPLER_DETAIL_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "minillm/sampler.h"

namespace minillm::detail {

/// Running sums along a draw's walk, kept every stride() terms, so that the
/// walk can start in the block where it ends instead of at the first term.
///
/// A draw (stage 5 of sample(), and sample_from()) returns the first term at
/// which the running sum, taken in double in a fixed order, exceeds target =
/// u * total. The terms are >= 0, so the running sums never decrease: every
/// term of the blocks before the first mark above target has a running sum
/// <= target and cannot be the answer. The walk starts at that block, from
/// the mark before it, which is the very double a walk from the first term
/// holds there: the same additions in the same order. So it ends at the same
/// term, and sum() is the total the draw scales. At most kMaxMarks marks,
/// on the stack: a walk costs one block and a binary search, not half the
/// vocabulary.
class Walk {
 public:
  static constexpr std::size_t kMaxMarks = 64;
  static constexpr std::size_t kMinStride = 64;

  /// A walk over terms 0 .. n - 1.
  explicit Walk(std::size_t n)
      : n_(n), stride_(std::max(kMinStride, (n + kMaxMarks - 1) / kMaxMarks)) {}

  std::size_t size() const { return n_; }

  /// The sum, in double, of term(0) .. term(n - 1), each called once and in
  /// that order (so a term may compute and store its value). Keeps the
  /// running sum at the end of every full block.
  template <class Term>
  double sum(Term&& term) {
    count_ = 0;
    double total = 0.0;
    for (std::size_t start = 0; start < n_; start += stride_) {
      const std::size_t end = std::min(n_, start + stride_);
      for (std::size_t j = start; j < end; ++j) total += term(j);
      if (end - start == stride_) marks_[count_++] = total;
    }
    return total;
  }

  /// The first j at which the running sum of term(0) .. term(j) exceeds
  /// target, or size() if none does. term must return what it returned to
  /// sum(), and every value must be >= 0.
  template <class Term>
  std::size_t find(double target, Term&& term) const {
    const double* const first = marks_.data();
    const auto block =
        static_cast<std::size_t>(std::upper_bound(first, first + count_, target) - first);
    double cumulative = block == 0 ? 0.0 : marks_[block - 1];
    for (std::size_t j = block * stride_; j < n_; ++j) {
      cumulative += term(j);
      if (target < cumulative) return j;
    }
    return n_;
  }

 private:
  std::size_t n_;
  std::size_t stride_;
  std::size_t count_ = 0;
  std::array<double, kMaxMarks> marks_{};
};

/// What stages 1-4 leave for stage 5, in the scratch row they ran on: an id
/// that sample() returns without a draw (`only` >= 0); or every id, in id
/// order (`all`: no top-k, no top-p), with `walk` holding the marks of
/// `total`'s sum; or the candidates the draw walks, in walk order. Every
/// candidate's weight sits in the scratch at its id; `total` is their sum,
/// taken in walk order.
struct Kept {
  std::int32_t only = -1;
  bool all = false;
  std::vector<std::int32_t> ids;  ///< unless `all`: the candidates in walk order
  double total = 0.0;
  Walk walk{0};
};

/// Sampler::sample on a copy of `logits`, without the copy when sample()
/// would only read them: greedy params with no repetition penalty, where
/// sample() is an argmax. Otherwise the copy goes to `scratch`. Throws what
/// sample() throws.
std::int32_t sample_row(Sampler& sampler, std::span<const float> logits,
                        std::span<const std::int32_t> history, std::vector<float>& scratch);

/// sample_from(weights)'s draw, once its checks have passed: `total` is the
/// weights' sum as `walk` took it, in id order. Consumes one RNG output.
std::int32_t draw(Sampler& sampler, std::span<const float> weights, double total,
                  const Walk& walk);

/// The row Sampler::distribution writes, held as stages 1-4 left it, so that
/// a draw or one probability costs no more than it needs:
///
///   prob(id)       distribution()'s probs[id], bit for bit
///   sample_from()  Sampler::sample_from of that row, maybe with one id's
///                  probability set to 0: the same id from the same one RNG
///                  output, with no zeros written, checked or summed
///   write()        the row itself, written into the scratch
///
/// Either of the last two may follow the other.
class RowDistribution {
 public:
  /// Stages 1-4 of distribution(logits, history, scratch), in scratch, which
  /// may be logits' own storage as for distribution(). Throws what
  /// distribution() throws. Reads sampler.params() only.
  RowDistribution(const Sampler& sampler, std::span<const float> logits,
                  std::span<const std::int32_t> history, std::span<float> scratch);

  /// distribution()'s probs[id], for id in [0, vocab).
  float prob(std::int32_t id) const;

  /// sampler.sample_from(row), `row` distribution()'s row with row[skip] set
  /// to 0 if skip >= 0: what verify_draft_token draws a one-hot draft's
  /// replacement from. -1, with the RNG untouched, if that leaves the row no
  /// mass, which takes skip >= 0.
  std::int32_t sample_from(Sampler& sampler, std::int32_t skip = -1);

  /// Writes distribution()'s row into the scratch.
  void write();

 private:
  /// Puts kept_.ids in id order, the order sample_from() sums a row in.
  void sort_ids();

  std::span<float> row_;  ///< weights, or probabilities once normalized_
  Kept kept_;
  bool normalized_ = false;  ///< the kept ids hold their probabilities
  bool ascending_ = false;   ///< kept_.ids is in id order
};

}  // namespace minillm::detail

#endif  // MINILLM_SRC_SAMPLING_SAMPLER_DETAIL_H
