// DraftModel — owned by the speculative-decoding workflow.
//
// A Model as the drafter (speculative.h). The plan: keep the ids whose keys
// and values the draft's cache holds; on each propose(), rewind to the
// longest common prefix with the new context, feed the rest of the context
// in one forward(), then draft token by token, each q_i from
// Sampler::distribution and each d_i from Sampler::sample_from.

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "minillm/model.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"

namespace minillm {

struct DraftModel::Impl {
  Impl(Model& draft_model, const SamplingParams& sampling)
      : model(&draft_model), sampler(sampling) {}

  Model* model;
  Sampler sampler;                  ///< the draft's own RNG
  std::vector<std::int32_t> cached;  ///< ids at positions [0, size) of the draft's cache
};

DraftModel::DraftModel(Model& model, const SamplingParams& sampling)
    : impl_(std::make_unique<Impl>(model, sampling)) {}

DraftModel::~DraftModel() = default;
DraftModel::DraftModel(DraftModel&&) noexcept = default;
DraftModel& DraftModel::operator=(DraftModel&&) noexcept = default;

std::int64_t DraftModel::vocab_size() const { return impl_->model->config().vocab_size; }

void DraftModel::propose(std::span<const std::int32_t>, std::int64_t, DraftProposal&) {
  throw std::logic_error("not implemented: DraftModel::propose (speculative workflow)");
}

void DraftModel::reset() {
  impl_->cached.clear();
  impl_->model->reset();
  impl_->sampler.reset();
}

}  // namespace minillm
