// quantize_q8_0 — F32 weights to Q8_0 blocks (loader.h).
//
// One scalar loop per block, written to be the definition rather than fast:
// every platform must produce the same bytes, and oracle/generate.py's
// q8_0_roundtrip reproduces them in torch to build the Q8_0 golden data. Each
// step is one correctly rounded float operation, so nothing here may be
// reassociated, vectorized with a reciprocal estimate, or built with
// -ffast-math. It runs once per weight at load time (about 0.2 s for the
// 135M weights of SmolLM2-135M).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "minillm/loader.h"

namespace minillm {
namespace {

[[noreturn]] void fail(const Tensor& src, std::int64_t block, const std::string& what) {
  throw std::invalid_argument("quantize_q8_0: " + src.to_string() + ": block " +
                              std::to_string(block) + " (elements " +
                              std::to_string(block * kQ8_0Block) + ".." +
                              std::to_string(block * kQ8_0Block + kQ8_0Block - 1) + ") " + what);
}

}  // namespace

Tensor quantize_q8_0(const Tensor& src) {
  if (src.dtype() != DType::F32) {
    throw std::invalid_argument("quantize_q8_0: input must be f32, got " + src.to_string());
  }
  if (src.is_empty()) return Tensor();
  const std::int64_t last = src.dim(src.ndim() - 1);
  if (last % kQ8_0Block != 0) {
    throw std::invalid_argument("quantize_q8_0: " + src.to_string() +
                                " needs a last dimension that is a multiple of " +
                                std::to_string(kQ8_0Block) + ", got " + std::to_string(last));
  }

  const Tensor in = src.is_contiguous() ? src : src.copy_contiguous();
  Tensor out = Tensor::empty(in.shape(), DType::Q8_0);
  const float* x = in.f32();
  auto* blocks = out.data_as<BlockQ8_0>();
  const std::int64_t n_blocks = in.numel() / kQ8_0Block;

  for (std::int64_t b = 0; b < n_blocks; ++b) {
    const float* xb = x + b * kQ8_0Block;
    float amax = 0.0f;
    for (std::int64_t j = 0; j < kQ8_0Block; ++j) {
      if (!std::isfinite(xb[j])) {
        fail(src, b, "holds the non-finite value " + std::to_string(xb[j]) + " at element " +
                         std::to_string(b * kQ8_0Block + j));
      }
      amax = std::max(amax, std::fabs(xb[j]));
    }

    BlockQ8_0& blk = blocks[b];
    blk.d = f32_to_f16(amax / 127.0f);
    if ((blk.d & 0x7c00u) == 0x7c00u) {
      fail(src, b, "has max |x| = " + std::to_string(amax) +
                       ", whose scale max|x| / 127 overflows f16 (largest 65504)");
    }
    // Quantize against the scale as stored, so the round trip q * d is
    // within d / 2 of x. Rounding d can only lower it by half an f16 ulp,
    // which pushes |x * id| past 127 only where d is an f16 subnormal; the
    // clamp is for exactly those blocks.
    const float d = f16_to_f32(blk.d);
    const float id = d >= std::numeric_limits<float>::min() ? 1.0f / d : 0.0f;
    for (std::int64_t j = 0; j < kQ8_0Block; ++j) {
      const float q = std::clamp(std::round(xb[j] * id), -127.0f, 127.0f);
      blk.qs[j] = static_cast<std::int8_t>(q);
    }
  }
  return out;
}

}  // namespace minillm
