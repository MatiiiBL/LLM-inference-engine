// The single place tolerances live.
//
// Do not write a tolerance literal in a test. If a comparison needs a looser
// bound than anything here, that is a conversation about this file (with the
// measured max abs / max rel error in hand), not a local override.
//
// Why anything is loose at all: fp32 addition is not associative, so any
// change in accumulation order — SIMD lanes, thread chunks, tiling, torch's
// pairwise reduction vs our sequential one — moves the last bits. The bound
// that matters is "does the error stay put as inputs grow", not "is it zero".
//
// Every number below is backed by a measurement against oracle/data/ on
// AppleClang 21 / arm64, torch 2.14, recorded in the comment next to it. The
// measured values come from running the suite with all tolerances set to zero
// and reading the reported errors. Redo that if you need to change one.
//
// See docs/ARCHITECTURE.md §5 for the policy.

#ifndef MINILLM_TESTS_COMMON_TOLERANCES_H
#define MINILLM_TESTS_COMMON_TOLERANCES_H

#include <cstdint>

namespace minillm::test {

/// |actual - expected| <= atol + rtol * |expected|
struct Tolerance {
  double rtol;
  double atol;
};

namespace tol {

/// Elementwise, no reduction: add, silu_mul, embedding. The same arithmetic in
/// the same order as torch, so only exp() differs, by a couple of ulps.
/// Measured: abs 3.6e-7, rel 2.2e-7 (silu_mul [8, 1536]); ops::silu_mul
/// against ref:: abs 9.5e-7, 22% of this bound.
inline constexpr Tolerance kElementwise{1e-6, 1e-7};

/// One reduction per row: rmsnorm, softmax. torch reduces pairwise, we reduce
/// sequentially, so the error grows with the row length.
/// Measured: abs 2.1e-6, rel 3.0e-6 (softmax over a [1, 49152] logit row);
/// abs 1.9e-6, rel 5.0e-7 (rmsnorm [8, 576]).
inline constexpr Tolerance kReduction{1e-5, 1e-6};

/// matmul: dot products over 576-1536 terms, freely reassociated.
///
/// atol carries this one, not rtol: with N(0, 1) inputs an output element is a
/// sum of k products and lands around sqrt(k) ~ 24-39, but individual elements
/// come out near zero, where the relative error is unbounded and meaningless.
/// atol 2e-4 is ~5e-6 relative to the natural output magnitude, so this still
/// catches a real kernel bug by a wide margin.
/// Measured (release), as the worst element's share of this bound:
///   ref::matmul against torch   13%, abs 6.9e-5 (lm_head [1, 576] x
///                               [4096, 576])
///   ops::matmul against torch   28%, abs 2.4e-4 (mlp_down, k = 1536)
///   ops::matmul against ref::   43%, abs 2.6e-4 (down_proj at m = 128,
///                               k = 1536; tests/matmul)
/// The largest abs is 3.4e-4, against ref:: at m = 8 and k = 1536. That is
/// over atol but 30% of the bound, since rtol adds to it there. rel
/// reaches 3e-2 against torch and 0.2 against ref::, on elements near zero.
/// The golden lm_head case trims the vocabulary from 49152 to 4096 rows, so
/// the true max over the full matrix is somewhat higher than measured.
inline constexpr Tolerance kMatmul{1e-4, 2e-4};

/// attention: a softmax plus a convex combination of V rows, so outputs stay
/// around the magnitude of V itself (~1 for N(0, 1) inputs) and the error is
/// far smaller than matmul's despite the same number of flops.
/// Measured: abs 6.0e-7, rel 8.6e-5 (q[8, 9, 64], kv[8, 3, 64]);
/// abs 1.2e-6, rel 3.1e-3 on a real layer's post-RoPE q/k/v, where the large
/// rel is an element of magnitude ~4e-4.
/// ops::attention (online softmax, polynomial exp) measured the same way:
/// abs 3.6e-7 on the three oracle cases, abs 1.3e-6 on the real layers, and
/// at most abs 3.3e-6 from ref::attention across tests/attention, that one
/// with logits near 100.
inline constexpr Tolerance kAttention{1e-4, 1e-5};

/// RoPE at small positions. The reference reproduces transformers' inv_freq
/// chain bit for bit, so this is tight. Use rope_tolerance() below whenever
/// positions can be large.
/// Measured: abs 2.4e-7, rel 6.3e-5 at positions 0-7 and at position 4000
/// alike — the error does not grow with position on this platform.
inline constexpr Tolerance kRope{1e-5, 1e-6};

/// Q/K/V and output projections inside an attention block — a matmul on real
/// weights, with room for inputs that already carry error. Real projection
/// outputs reach ~16 in magnitude but most sit well below 1, so unlike
/// kMatmul's N(0, 1) case rtol does real work here.
/// Measured (release; layers 0 and 15, oracle/data/attention/): abs 1.2e-5,
/// rel 3.9e-3 for q/k/v/o_proj each fed its golden input, the large rel
/// coming from elements near zero; abs 1.7e-5, rel 8.7e-3 for the whole block
/// chained from hidden_in. The worst single stage uses 10% of this bound and
/// the chained block 28%.
inline constexpr Tolerance kProjection{1e-4, 1e-5};

/// Per-layer hidden states. 30 layers of residual accumulation; the error at
/// layer i is roughly the error at layer i-1 plus one block's worth.
///
/// The error is set by the first token's row. SmolLM2 parks attention-sink
/// activations there, up to ~2e4 in a handful of channels, so that row's
/// residual sums run at magnitudes where one ulp is ~1e-3. The huge elements
/// themselves stay within 6e-6 relative (rtol covers them 16x over), but every
/// other element of the row inherits an absolute error of a few of those ulps
/// whatever its own size — hence atol does the work, and rtol stays small so
/// the large elements are not waved through.
/// Measured on the model/ prompts (release; asan gives the same numbers):
///   p0,  5 tokens: max abs 2.0e-2 (state 29, an element of 3212), max rel
///                  0.12; worst element uses 12% of this bound (state 11)
///   p1,  6 tokens: max abs 1.2e-2 (state 29), max rel 0.24; 14% (state 10)
///   p2, 15 tokens: max abs 6.8e-3 (state 29), max rel 0.46; 34% (state 29,
///                  an error of 2.1e-3 on an element of 1.5 in row 0)
/// The max rels come from elements near zero. The error does not grow with
/// prompt length: against torch on prefixes of one 444-token text (n = 32,
/// 64, 128, 256) the worst element uses 12-13% at every n, and past row 0 the
/// max abs error per position is 2e-4 to 1.5e-3, flat from position 8 to 255.
/// (A one-off measurement: neither that text nor its torch run is in the
/// repository, here or under kLogits.)
inline constexpr Tolerance kHiddenState{1e-4, 6e-3};

/// Final logits (the last row): hidden-state drift plus a [vocab, hidden]
/// matmul. The final norm brings the hidden state back to O(1), so the drift
/// stays small. Greedy token IDS are still compared exactly: a logit tolerance
/// never excuses a divergent token.
/// Measured (release): max abs 4.6e-5 / 3.8e-5 / 3.9e-5 and max rel 5.7e-2 /
/// 1.8e-3 / 3.1e-2 for p0 / p1 / p2, at most 10% of this bound. The same
/// 444-token text at n = 32-256 peaks at 9.3e-5 (22%, n = 128). Prefill then
/// one decode step against a one-shot prefill of the same tokens — the m = 1
/// and m = n matmul paths — differ by at most 3.8e-5 (at most 10% of this
/// bound) over the three prompts in f32, bf16 and q8_0.
inline constexpr Tolerance kLogits{1e-4, 3e-4};

/// Q8_0 weights need no tolerance of their own against
/// oracle/data/model_q8_0/ (torch on the rounded weights): kHiddenState and
/// kLogits above apply as they are. Measured (release; asan the same):
/// hidden states worst 8.5% / 2.8% / 2.4% of kHiddenState and logits max abs
/// 5.1e-5 / 4.6e-5 / 3.0e-5 (at most 9.1% of kLogits) for p0 / p1 / p2.
///
/// The one Q8_0 entry is a quality budget, not a comparison tolerance: the
/// mean KL(fp32 engine || Q8_0 engine), in nats per position, teacher-forced
/// (proposal 14, §5.3 layer 4). It moves only if the format or the quantizer
/// changes (kernel reassociation moves KL by ~1e-8), and a quantizer that
/// truncates instead of rounding is 2.8-3.4x over it on every set.
/// Measured (release): 7.71e-3 / 2.89e-3 / 1.86e-3 on the oracle prompts
/// plus their fp32 continuations (218 positions), the prose corpus (1060)
/// and the code corpus (2748), as proposal 14 did; the budget is ~1.3-1.4x
/// that, 72-77% used.
struct KlBudget {
  double oracle_prompts;
  double prose;
  double code;
};
inline constexpr KlBudget kQ8_0KlMean{1.0e-2, 4.0e-3, 2.5e-3};

}  // namespace tol

/// RoPE tolerance for data containing positions up to `max_position`.
///
/// The rotation angle is `position * inv_freq[i]` evaluated in float32. Two
/// implementations whose inv_freq differs by one ulp (6e-8 relative — one
/// different libm powf is enough) therefore disagree on the angle by up to
/// `position * 6e-8` radians, and cos/sin are 1-Lipschitz, so that error
/// appears undiminished in the output: 5e-7 at position 8, 5e-4 at position
/// 8192. A single fixed atol would be either too loose to catch a real bug at
/// position 0 or too tight to pass at position 8000.
///
/// minillm's reference reproduces transformers' inv_freq exactly on the
/// platforms we test — the suite passes at the tight kRope bound with this
/// allowance set to zero — so the allowance exists only so that a different
/// math library does not turn into a mystery failure.
inline Tolerance rope_tolerance(std::int64_t max_position) {
  const double angle_slack = 1.5e-7 * static_cast<double>(max_position);
  return Tolerance{tol::kRope.rtol, tol::kRope.atol + angle_slack};
}

}  // namespace minillm::test

#endif  // MINILLM_TESTS_COMMON_TOLERANCES_H
