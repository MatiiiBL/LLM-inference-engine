// SpeculativeDecoder and the rejection rule — owned by the
// speculative-decoding workflow.
//
// speculative.h documents the step; design/spec-decoding-and-paged-kv.md §2
// has the argument for why it is exact and the plan for the tests.

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "minillm/model.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"

namespace minillm {
namespace {

[[noreturn]] void bad_argument(const std::string& message) {
  throw std::invalid_argument("SpeculativeDecoder: " + message);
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

TokenVerdict verify_draft_token(std::span<const float>, std::span<const float>, std::int32_t,
                                Sampler&, std::span<float>) {
  throw std::logic_error("not implemented: verify_draft_token (speculative workflow)");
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

  Model* target;
  DraftSource* draft;
  SamplingParams sampling;
  SpeculativeParams params;
  Sampler sampler;  ///< the decoder's RNG: acceptance tests, replacements, bonuses
  SpeculativeStats stats;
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

SpeculativeGeneration SpeculativeDecoder::generate(std::span<const std::int32_t>, std::int64_t,
                                                   std::int32_t,
                                                   const std::function<void(std::int32_t)>&) {
  throw std::logic_error("not implemented: SpeculativeDecoder::generate (speculative workflow)");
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
