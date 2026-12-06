// The attention kernel, shared by ops::attention (attention.cpp) and
// paged_attention (paged_attention.cpp). Private to src/attention/.
//
// Causal grouped-query attention in one pass over the keys, with an online
// softmax (the flash-attention recurrence, on a CPU):
//
//   * Keys are visited in blocks of kKeyBlock. A head's scores for one block
//     live on the stack; its running max and running sum are updated once
//     per block, and the output accumulated so far is rescaled only when the
//     max grows. The kernel therefore has no length limit, and allocates
//     nothing but the split rows' scratch (below), which each thread keeps
//     from call to call.
//   * The query heads that share a KV head (one GQA group) are processed as
//     tiles of up to kMaxTile heads, and every K or V vector loaded is used by
//     every head of the tile. Loads, not multiplies, are what bound this
//     kernel, so a tile of three runs close to three times the heads per
//     cycle of one head at a time.
//   * The inner loops keep their working set in registers: the tile's query
//     slices while scoring a block of keys, its output slices while summing
//     the block's V rows. Accumulating the output in memory instead makes
//     every key wait on the previous key's stores.
//   * Arithmetic is spelled out on 4-float vectors (f32x4), the softmax's
//     max, exp and sum included. Left to itself the auto-vectorizer builds
//     the dot products out of 2-wide operations and cannot vectorize the
//     reductions at all without -ffast-math, which this file does not need:
//     every reassociation is written out explicitly.
//   * Threads split the (query row, KV head) pairs: a unit. A prefill has
//     hundreds of units, but a decode step has n_kv_heads of them (3 on
//     SmolLM2) and a speculative verification pass a few times that, too
//     few to keep every thread busy however long the context.
//   * So a row of at least kSplitMinKeys keys is split along its keys
//     (split-K, or flash-decoding): it is computed as consecutive splits of
//     kSplitKeys keys, each a fresh online softmax that yields a partial
//     (max, sum, unnormalized output) per head, and the partials are then
//     folded in split order (merge_split) and normalized once. Where the
//     splits are is a function of the row's key count alone — never of the
//     thread count, the number of rows in the pass or where the keys live —
//     and the fold is the same left fold in the same order whoever computes
//     the partials. When a call has fewer units than threads, the splits
//     are spread over the threads as work items of their own and folded
//     after (run_split); otherwise each unit's thread computes its splits
//     one after another, folding as it goes (attend). Both do the same
//     arithmetic on the same values, so a row's output depends only on its
//     query and its keys: it is the same at any thread count, and the same
//     in a prefill or verification pass as in a one-token decode at its
//     position.
//
//     The split changes the summation order, not just the schedule: a split
//     row is not bit for bit what the unsplit kernel would give, and rows of
//     fewer than kSplitMinKeys keys are computed exactly as before. A split
//     row sits as close to ref::attention as an unsplit one, within
//     tol::kAttention (see the measurements in tests/common/tolerances.h).
//
// Where the keys live is the one thing the two callers differ in, so the
// kernel reads them through a key source (see attend_keys()): a contiguous view
// is one run of keys per block of kKeyBlock, a paged sequence one run per
// cache block that the kKeyBlock block overlaps. The kKeyBlock blocks
// themselves are the same either way, and every score and every output
// element is accumulated over the same keys in the same order whatever the
// runs are, so a source changes where values are loaded from and nothing
// else: paged_attention computes bit for bit what ops::attention computes
// on the same keys gathered into one view. That includes split rows, whose
// splits start at multiples of kSplitKeys whatever the source.

#ifndef MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
#define MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <type_traits>
#include <vector>

#include "minillm/runtime.h"

namespace minillm::attention_detail {

/// Smallest share of a call worth handing to another thread, in multiply-adds.
inline constexpr std::int64_t kMinChunkMacs = std::int64_t{1} << 13;

/// Keys per block. One block's scores for a tile sit on the stack.
inline constexpr std::int64_t kKeyBlock = 128;
/// Query heads per tile. Three heads' kSlice-float query or output slices
/// are 24 vectors, which leaves room for the loads in NEON's 32 registers.
/// SmolLM2's GQA group is exactly 3; a larger group takes several tiles.
inline constexpr std::int64_t kMaxTile = 3;
/// Floats of head_dim handled per pass over a block. head_dim % kSlice
/// trailing dimensions go through a scalar loop.
inline constexpr std::int64_t kSlice = 32;

/// Keys per split of a split row (see the top of this file). A multiple of
/// kKeyBlock, so a split is whole key blocks but for the row's last one.
/// Two blocks: a decode step's 3 units of 2048 keys make 24 work items,
/// 6 per thread at 4 threads and 2-3 at 10, while a split costs one fresh
/// start, one fold (two exps and 2 * head_dim multiply-adds per head) and
/// head_dim + 2 floats of scratch per head, against its own 256 * 2 *
/// head_dim multiply-adds per head.
inline constexpr std::int64_t kSplitKeys = 256;
/// Rows of fewer keys are not split, and compute exactly what they did
/// before the split existed. Both constants are a starting point chosen by
/// that arithmetic, not by timing it. They decide which rows' bits change,
/// so retuning them means measuring against ref::attention again, not only
/// timing (tests/common/tolerances.h, kAttention).
inline constexpr std::int64_t kSplitMinKeys = 2 * kSplitKeys;
static_assert(kSplitKeys % kKeyBlock == 0, "a split is whole key blocks");

/// How many splits a row of n_keys keys is computed in: 1 below
/// kSplitMinKeys, otherwise ceil(n_keys / kSplitKeys). A function of the key
/// count and nothing else, which is what keeps split rows thread-invariant.
inline std::int64_t n_splits(std::int64_t n_keys) {
  return n_keys < kSplitMinKeys ? 1 : (n_keys + kSplitKeys - 1) / kSplitKeys;
}

/// Split c of a row of n_keys keys in `splits` splits is keys
/// [c * kSplitKeys, split_end(c, splits, n_keys)).
inline std::int64_t split_end(std::int64_t c, std::int64_t splits, std::int64_t n_keys) {
  return c + 1 == splits ? n_keys : (c + 1) * kSplitKeys;
}

/// Four floats in one SIMD register: NEON on arm64, SSE on x86-64. GCC and
/// Clang, the supported compilers, lower arithmetic on it directly to vector
/// instructions. Comparisons yield an i32x4 lane mask usable with ?:.
using f32x4 = float __attribute__((vector_size(16)));
using i32x4 = std::int32_t __attribute__((vector_size(16)));

inline f32x4 load4(const float* p) {
  f32x4 v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

inline void store4(float* p, f32x4 v) { std::memcpy(p, &v, sizeof(v)); }

inline f32x4 splat4(float x) { return f32x4{x, x, x, x}; }

inline float sum4(f32x4 v) { return (v[0] + v[2]) + (v[1] + v[3]); }

/// e^x for x <= 0, four lanes at a time — the softmax only ever exponentiates
/// scores minus their running max. Cody-Waite reduction x = n ln2 + r with
/// |r| <= ln2 / 2, the Cephes degree-5 polynomial for e^r, and 2^n built
/// directly in the exponent bits.
///
/// Measured over every float in [-87.34, 0]: at most 1.01 ulp from the
/// correctly rounded result (libm's expf: 0.51 ulp). Below -87.34, where e^x
/// drops under the smallest normal float (1.2e-38), the result is exactly 0
/// rather than a denormal; next to the block's largest weight, which is 1,
/// that is invisible. NaN propagates and -inf gives 0.
inline f32x4 exp4(f32x4 x) {
  constexpr float kMin = -87.33654f;      // e^kMin = 2^-126
  constexpr float kLog2e = 1.44269504088896341f;
  constexpr float kLn2Hi = 0.693359375f;  // few mantissa bits: n * kLn2Hi is exact
  constexpr float kLn2Lo = -2.12194440e-4f;
  constexpr float kRound = 12582912.0f;   // 1.5 * 2^23: adding it rounds to an integer

  const i32x4 underflow = x < kMin;
  x = underflow ? splat4(kMin) : x;
  const f32x4 t = x * kLog2e + kRound;
  const f32x4 n = t - kRound;
  const f32x4 r = (x - n * kLn2Hi) - n * kLn2Lo;

  f32x4 p = 1.9875691500e-4f * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const f32x4 er = (p * (r * r) + r) + 1.0f;

  // t's low mantissa bits hold n exactly; rebias it as a float exponent.
  const i32x4 n_bits = std::bit_cast<i32x4>(t) - std::bit_cast<i32x4>(splat4(kRound));
  const f32x4 two_n = std::bit_cast<f32x4>((n_bits + 127) << 23);
  return underflow ? splat4(0.0f) : er * two_n;
}

/// One block's scores for a tile: s[h][j] for head h of the tile, key j of
/// the block.
template <std::int64_t kHeads>
using Scores = float[kHeads][kKeyBlock];

/// s[h][j0 + j] += dot(q_h[0:kSlice], k_j[0:kSlice]) for each head h of the
/// tile and each of n keys. q_h is h * head_dim floats past q and k_j is
/// j * k_stride floats past k. The tile's query slices stay in registers,
/// and each K vector is loaded once for all kHeads heads.
template <std::int64_t kHeads>
void add_slice_scores(const float* q, std::int64_t head_dim, const float* k,
                      std::int64_t k_stride, std::int64_t n, Scores<kHeads>& s, std::int64_t j0) {
  constexpr std::int64_t kVecs = kSlice / 4;
  f32x4 qv[kHeads][kVecs];
  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t i = 0; i < kVecs; ++i) qv[h][i] = load4(q + h * head_dim + 4 * i);
  }

  for (std::int64_t j = 0; j < n; ++j) {
    const float* kj = k + j * k_stride;
    f32x4 acc[kHeads] = {};
    for (std::int64_t i = 0; i < kVecs; ++i) {
      const f32x4 kv = load4(kj + 4 * i);
      for (std::int64_t h = 0; h < kHeads; ++h) acc[h] += qv[h][i] * kv;
    }
    for (std::int64_t h = 0; h < kHeads; ++h) s[h][j0 + j] += sum4(acc[h]);
  }
}

/// out_h[0:kSlice] += sum over j of p[h][j0 + j] * v_j[0:kSlice] for each
/// head h of the tile and each of n values, out_h being h * head_dim floats
/// past out. The tile's output slices stay in registers, and each V vector
/// is loaded once for all heads.
template <std::int64_t kHeads>
void add_slice_weighted_sum(const Scores<kHeads>& p, std::int64_t j0, const float* v,
                            std::int64_t v_stride, std::int64_t n, float* out,
                            std::int64_t head_dim) {
  constexpr std::int64_t kVecs = kSlice / 4;
  f32x4 acc[kHeads][kVecs];
  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t i = 0; i < kVecs; ++i) acc[h][i] = load4(out + h * head_dim + 4 * i);
  }

  for (std::int64_t j = 0; j < n; ++j) {
    const float* vj = v + j * v_stride;
    f32x4 pj[kHeads];
    for (std::int64_t h = 0; h < kHeads; ++h) pj[h] = splat4(p[h][j0 + j]);
    for (std::int64_t i = 0; i < kVecs; ++i) {
      const f32x4 vv = load4(vj + 4 * i);
      for (std::int64_t h = 0; h < kHeads; ++h) acc[h][i] += pj[h] * vv;
    }
  }

  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t i = 0; i < kVecs; ++i) store4(out + h * head_dim + 4 * i, acc[h][i]);
  }
}

/// Turns one block of raw dot products s[0, n) into softmax weights relative
/// to the head's running max, and folds them into the running sum. If the
/// block raises the max, the head's partial output, accumulated against the
/// old max, is rescaled first.
inline void softmax_block(float* s, std::int64_t n, float scale, bool first_block,
                          float& running_max, float& running_sum, float* out,
                          std::int64_t head_dim) {
  // Scale, and take the block max four lanes at a time. max is exact, so the
  // lane split cannot change the result.
  std::int64_t j = 0;
  f32x4 max4 = splat4(-std::numeric_limits<float>::infinity());
  for (; j + 4 <= n; j += 4) {
    const f32x4 x = load4(s + j) * scale;
    store4(s + j, x);
    max4 = x > max4 ? x : max4;
  }
  float block_max = std::max(std::max(max4[0], max4[1]), std::max(max4[2], max4[3]));
  for (; j < n; ++j) {
    s[j] *= scale;
    block_max = std::max(block_max, s[j]);
  }

  if (block_max > running_max) {
    if (!first_block) {  // before the first block there is nothing to rescale
      const float correction = std::exp(running_max - block_max);
      running_sum *= correction;
      for (std::int64_t d = 0; d < head_dim; ++d) out[d] *= correction;
    }
    running_max = block_max;
  }

  // Weights, four lanes at a time. The last partial vector is padded with
  // -inf, whose weight is exactly 0.
  const float m = running_max;
  f32x4 total = splat4(0.0f);
  for (j = 0; j + 4 <= n; j += 4) {
    const f32x4 w = exp4(load4(s + j) - m);
    store4(s + j, w);
    total += w;
  }
  if (j < n) {
    f32x4 x = splat4(-std::numeric_limits<float>::infinity());
    for (std::int64_t l = 0; j + l < n; ++l) x[l] = s[j + l] - m;
    const f32x4 w = exp4(x);
    for (std::int64_t l = 0; j + l < n; ++l) s[j + l] = w[l];
    total += w;
  }
  running_sum += sum4(total);
}

/// The keys and values of one KV head as one strided view: key j at
/// k + j * k_stride, its value at v + j * v_stride. What ops::attention
/// reads.
struct ContiguousKeys {
  const float* k;
  std::int64_t k_stride;
  const float* v;
  std::int64_t v_stride;

  /// The key source protocol attend_keys() uses: calls
  /// f(offset, k, k_stride, v, v_stride, count) for runs of consecutive keys
  /// that together cover keys [begin, begin + n) in increasing order, the
  /// run's first key being key begin + offset. A run's keys are k_stride
  /// floats apart, and its values v_stride.
  template <class F>
  void for_each_run(std::int64_t begin, std::int64_t n, F&& f) const {
    f(std::int64_t{0}, k + begin * k_stride, k_stride, v + begin * v_stride, v_stride, n);
  }
};

/// One query token against keys [begin, end) of one KV head, for a tile of
/// kHeads consecutive query heads of that head's group, from a fresh online
/// softmax and left unnormalized: for each head h of the tile,
///
///   max[h]  the largest scaled score over the keys
///   sum[h]  the sum over the keys of e^(score - max[h])
///   out_h   the sum over the keys of e^(score - max[h]) * v
///
/// out_h / sum[h] is the head's attention over those keys alone.
///
///   q, out    kHeads rows of head_dim floats, contiguous; out is overwritten
///   keys      that KV head's keys and values: a source with for_each_run(),
///             as ContiguousKeys documents it
///   max, sum  kHeads floats each, overwritten
///
/// A run boundary inside a block of kKeyBlock keys changes nothing but where
/// the loads come from: each score and each output element is still summed
/// over the same terms in the same order.
template <std::int64_t kHeads, class Keys>
void attend_keys(const float* q, float* out, const Keys& keys, std::int64_t begin,
                 std::int64_t end, std::int64_t head_dim, float scale, float* max, float* sum) {
  Scores<kHeads> s;
  float running_max[kHeads];
  float running_sum[kHeads];
  for (std::int64_t h = 0; h < kHeads; ++h) {
    running_max[h] = -std::numeric_limits<float>::infinity();
    running_sum[h] = 0.0f;
  }
  std::fill_n(out, kHeads * head_dim, 0.0f);
  const std::int64_t sliced = head_dim - head_dim % kSlice;

  for (std::int64_t j0 = begin; j0 < end; j0 += kKeyBlock) {
    const std::int64_t n_block = std::min(kKeyBlock, end - j0);

    for (std::int64_t h = 0; h < kHeads; ++h) std::fill_n(s[h], n_block, 0.0f);
    keys.for_each_run(j0, n_block,
                      [&](std::int64_t jr, const float* k, std::int64_t k_stride, const float*,
                          std::int64_t, std::int64_t n) {
                        for (std::int64_t d = 0; d < sliced; d += kSlice) {
                          add_slice_scores<kHeads>(q + d, head_dim, k + d, k_stride, n, s, jr);
                        }
                        for (std::int64_t d = sliced; d < head_dim; ++d) {
                          for (std::int64_t h = 0; h < kHeads; ++h) {
                            for (std::int64_t j = 0; j < n; ++j) {
                              s[h][jr + j] += q[h * head_dim + d] * k[j * k_stride + d];
                            }
                          }
                        }
                      });

    for (std::int64_t h = 0; h < kHeads; ++h) {
      softmax_block(s[h], n_block, scale, j0 == begin, running_max[h], running_sum[h],
                    out + h * head_dim, head_dim);
    }

    // Unnormalized; the caller divides by the sum once every key is in.
    keys.for_each_run(j0, n_block,
                      [&](std::int64_t jr, const float*, std::int64_t, const float* v,
                          std::int64_t v_stride, std::int64_t n) {
                        for (std::int64_t d = 0; d < sliced; d += kSlice) {
                          add_slice_weighted_sum<kHeads>(s, jr, v + d, v_stride, n, out + d,
                                                         head_dim);
                        }
                        for (std::int64_t d = sliced; d < head_dim; ++d) {
                          for (std::int64_t h = 0; h < kHeads; ++h) {
                            float acc = out[h * head_dim + d];
                            for (std::int64_t j = 0; j < n; ++j) {
                              acc += s[h][jr + j] * v[j * v_stride + d];
                            }
                            out[h * head_dim + d] = acc;
                          }
                        }
                      });
  }

  for (std::int64_t h = 0; h < kHeads; ++h) {
    max[h] = running_max[h];
    sum[h] = running_sum[h];
  }
}

/// Folds the next split's partial of one head (part_max, part_sum, part)
/// into the head's state so far (max, sum, out), both unnormalized as
/// attend_keys() leaves them: each side is rescaled to the larger of the two
/// maxima and the two are added. One of the two factors is e^0, exactly 1.
///
/// The fold of a row's splits is always this function applied in split
/// order, to the partials attend_keys() computed for them: attend() and
/// run_split() differ only in where the partials are kept in between.
inline void merge_split(float& max, float& sum, float* out, float part_max, float part_sum,
                        const float* part, std::int64_t head_dim) {
  const float m = std::max(max, part_max);
  const float a = std::exp(max - m);
  const float b = std::exp(part_max - m);
  sum = sum * a + part_sum * b;
  for (std::int64_t d = 0; d < head_dim; ++d) out[d] = out[d] * a + part[d] * b;
  max = m;
}

/// out /= sum: the last step of every row, split or not.
inline void normalize(float* out, float sum, std::int64_t head_dim) {
  for (std::int64_t d = 0; d < head_dim; ++d) out[d] /= sum;
}

/// Scratch for split rows, one per thread and kept between calls, like the
/// matmul panels (ops/f32_panel.h): a call allocates only while it is longer
/// than every call before it on its thread.
struct SplitScratch {
  /// attend(): one split's partial output for a tile, up to kMaxTile *
  /// head_dim floats.
  std::vector<float> part;
  /// run_split(): where each unit's work items start, and their partials.
  std::vector<std::int64_t> first;
  std::vector<float> partials;
};

inline SplitScratch& split_scratch() {
  thread_local SplitScratch scratch;
  return scratch;
}

/// One query token against keys [0, n_keys) of one KV head, for a tile of
/// kHeads consecutive query heads of that head's group: out is overwritten
/// with their attention. Arguments as attend_keys() has them.
///
/// A row of n_splits(n_keys) > 1 splits is computed split by split on this
/// thread: split 0 straight into out, every later one into scratch and then
/// folded into out by merge_split(). run_split() computes the same splits
/// on several threads and folds them the same way.
template <std::int64_t kHeads, class Keys>
void attend(const float* q, float* out, const Keys& keys, std::int64_t n_keys,
            std::int64_t head_dim, float scale) {
  float row_max[kHeads];
  float row_sum[kHeads];
  const std::int64_t splits = n_splits(n_keys);
  attend_keys<kHeads>(q, out, keys, 0, split_end(0, splits, n_keys), head_dim, scale, row_max,
                      row_sum);
  if (splits > 1) {
    std::vector<float>& buffer = split_scratch().part;
    const auto part_floats = static_cast<std::size_t>(kHeads * head_dim);
    if (buffer.size() < part_floats) buffer.resize(part_floats);
    float* part = buffer.data();
    for (std::int64_t c = 1; c < splits; ++c) {
      float part_max[kHeads];
      float part_sum[kHeads];
      attend_keys<kHeads>(q, part, keys, c * kSplitKeys, split_end(c, splits, n_keys), head_dim,
                          scale, part_max, part_sum);
      for (std::int64_t h = 0; h < kHeads; ++h) {
        merge_split(row_max[h], row_sum[h], out + h * head_dim, part_max[h], part_sum[h],
                    part + h * head_dim, head_dim);
      }
    }
  }
  for (std::int64_t h = 0; h < kHeads; ++h) normalize(out + h * head_dim, row_sum[h], head_dim);
}

/// Calls f(std::integral_constant<std::int64_t, tile>{}, h0) for each tile
/// [h0, h0 + tile) of up to kMaxTile query heads, in order, that together
/// cover [h_begin, h_end): the tiles of one GQA group.
template <class F>
void for_each_tile(std::int64_t h_begin, std::int64_t h_end, F&& f) {
  static_assert(kMaxTile == 3, "instantiate every tile size");
  for (std::int64_t h0 = h_begin; h0 < h_end;) {
    const std::int64_t tile = std::min(kMaxTile, h_end - h0);
    switch (tile) {
      case 3: f(std::integral_constant<std::int64_t, 3>{}, h0); break;
      case 2: f(std::integral_constant<std::int64_t, 2>{}, h0); break;
      default: f(std::integral_constant<std::int64_t, 1>{}, h0); break;
    }
    h0 += tile;
  }
}

/// run() for a call with fewer units than threads and at least one split
/// row: the work items are the units' splits rather than the units, so a
/// decode step's 3 units of 2048 keys become 24 items. Two passes over the
/// pool:
///
///   1. Each item computes one split's partial (attend_keys()) for every
///      query head of its unit's group, into scratch. The item of an
///      unsplit unit (a row of the pass shorter than kSplitMinKeys) is the
///      whole unit and writes its output directly, through attend().
///   2. Each split unit's partials are folded in split order (merge_split())
///      and normalized, as attend() folds them.
///
/// Arguments as run() has them; n_tokens > 0.
template <class KeysFor>
void run_split(const float* q, float* out, std::int64_t n_tokens, std::int64_t n_q_heads,
               std::int64_t n_kv_heads, std::int64_t head_dim, std::int64_t start_pos,
               float scale, const KeysFor& keys_for) {
  const std::int64_t group = n_q_heads / n_kv_heads;
  const std::int64_t units = n_tokens * n_kv_heads;

  // The calling thread's scratch. The bodies below also run on other
  // threads, so they reach it through these pointers, never through
  // split_scratch(), which would hand each thread its own.
  SplitScratch& scratch = split_scratch();
  scratch.first.resize(static_cast<std::size_t>(units + 1));
  std::int64_t* const first = scratch.first.data();  // unit u's items: [first[u], first[u + 1])
  std::int64_t items = 0;
  std::int64_t most_splits = 1;
  std::int64_t total_macs = 0;
  for (std::int64_t u = 0; u < units; ++u) {
    // Unit u as run() numbers it: row n_tokens - 1 - u / n_kv_heads.
    const std::int64_t n_keys = start_pos + n_tokens - u / n_kv_heads;
    const std::int64_t splits = n_splits(n_keys);
    first[u] = items;
    items += splits;
    most_splits = std::max(most_splits, splits);
    total_macs += 2 * group * head_dim * n_keys;
  }
  first[units] = items;

  // Item i's partial: out[group][head_dim], then max[group], then sum[group].
  // An unsplit unit's item leaves its slot unused.
  const std::int64_t slot_floats = group * (head_dim + 2);
  const auto partial_floats = static_cast<std::size_t>(items * slot_floats);
  if (scratch.partials.size() < partial_floats) scratch.partials.resize(partial_floats);
  float* const partials = scratch.partials.data();
  const auto slot_max = [&](float* slot) { return slot + group * head_dim; };
  const auto slot_sum = [&](float* slot) { return slot + group * (head_dim + 1); };

  const auto compute = [&](std::int64_t begin, std::int64_t end) {
    // The unit of item `begin`: the last u with first[u] <= begin.
    std::int64_t u = std::upper_bound(first, first + units + 1, begin) - first - 1;
    for (std::int64_t i = begin; i < end; ++i) {
      while (first[u + 1] <= i) ++u;
      const std::int64_t t = n_tokens - 1 - u / n_kv_heads;
      const std::int64_t g = u % n_kv_heads;
      const std::int64_t n_keys = start_pos + t + 1;
      const std::int64_t splits = first[u + 1] - first[u];
      const std::int64_t c = i - first[u];
      const auto keys = keys_for(g);
      float* const slot = partials + i * slot_floats;
      for_each_tile(g * group, (g + 1) * group, [&](auto tile, std::int64_t h0) {
        constexpr std::int64_t kHeads = decltype(tile)::value;
        const float* qt = q + (t * n_q_heads + h0) * head_dim;
        if (splits == 1) {
          attend<kHeads>(qt, out + (t * n_q_heads + h0) * head_dim, keys, n_keys, head_dim,
                         scale);
          return;
        }
        const std::int64_t h = h0 - g * group;  // the tile's first head within the group
        attend_keys<kHeads>(qt, slot + h * head_dim, keys, c * kSplitKeys,
                            split_end(c, splits, n_keys), head_dim, scale, slot_max(slot) + h,
                            slot_sum(slot) + h);
      });
    }
  };
  const std::int64_t item_macs = std::max<std::int64_t>(1, total_macs / items);
  kernel_parallel_for(items, (kMinChunkMacs + item_macs - 1) / item_macs, total_macs,
                      std::ref(compute));

  const auto fold = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t u = begin; u < end; ++u) {
      const std::int64_t splits = first[u + 1] - first[u];
      if (splits == 1) continue;  // written in pass 1
      const std::int64_t t = n_tokens - 1 - u / n_kv_heads;
      const std::int64_t g = u % n_kv_heads;
      float* const slots = partials + first[u] * slot_floats;
      for (std::int64_t h = 0; h < group; ++h) {
        float* const o = out + (t * n_q_heads + g * group + h) * head_dim;
        std::copy_n(slots + h * head_dim, head_dim, o);
        float row_max = slot_max(slots)[h];
        float row_sum = slot_sum(slots)[h];
        for (std::int64_t c = 1; c < splits; ++c) {
          float* const slot = slots + c * slot_floats;
          merge_split(row_max, row_sum, o, slot_max(slot)[h], slot_sum(slot)[h],
                      slot + h * head_dim, head_dim);
        }
        normalize(o, row_sum, head_dim);
      }
    }
  };
  const std::int64_t fold_macs = std::max<std::int64_t>(1, 2 * group * head_dim * most_splits);
  kernel_parallel_for(units, (kMinChunkMacs + fold_macs - 1) / fold_macs, fold_macs * units,
                      std::ref(fold));
}

/// The whole call, once the caller has validated it: out = attention of q
/// over keys [0, start_pos + t] for each query row t.
///
///   q, out    [n_tokens, n_q_heads, head_dim] F32, contiguous
///   keys_for  keys_for(g) is KV head g's key source (see ContiguousKeys)
template <class KeysFor>
void run(const float* q, float* out, std::int64_t n_tokens, std::int64_t n_q_heads,
         std::int64_t n_kv_heads, std::int64_t head_dim, std::int64_t start_pos, float scale,
         const KeysFor& keys_for) {
  const std::int64_t group = n_q_heads / n_kv_heads;
  const std::int64_t units = n_tokens * n_kv_heads;
  if (units == 0) return;

  // Fewer units than threads leaves threads idle, unless the long rows are
  // spread over them split by split. Which path runs changes nothing in the
  // result (see the top of this file), so it may depend on the thread count.
  // The last row has the most keys.
  if (units < num_threads() && n_splits(start_pos + n_tokens) > 1) {
    run_split(q, out, n_tokens, n_q_heads, n_kv_heads, head_dim, start_pos, scale, keys_for);
    return;
  }

  // Unit u is one (query row, KV head) pair: every query head of that KV
  // head's group, for that row. Rows are numbered from the last, so the
  // pairs with the most keys are claimed first and the cheap ones even out
  // the end.
  const auto body = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t u = begin; u < end; ++u) {
      const std::int64_t t = n_tokens - 1 - u / n_kv_heads;
      const std::int64_t g = u % n_kv_heads;
      // Query row t sits at absolute position start_pos + t and may look at key
      // positions 0 .. start_pos + t inclusive.
      const std::int64_t n_keys = start_pos + t + 1;

      // Query heads g * group .. (g + 1) * group - 1 read KV head g.
      const auto keys = keys_for(g);
      for_each_tile(g * group, (g + 1) * group, [&](auto tile, std::int64_t h0) {
        constexpr std::int64_t kHeads = decltype(tile)::value;
        attend<kHeads>(q + (t * n_q_heads + h0) * head_dim, out + (t * n_q_heads + h0) * head_dim,
                       keys, n_keys, head_dim, scale);
      });
    }
  };
  // Multiply-adds per unit, for a row of average length: q·k and p·v.
  const std::int64_t unit_macs =
      std::max<std::int64_t>(1, 2 * group * head_dim * (start_pos + (n_tokens + 1) / 2));
  kernel_parallel_for(units, (kMinChunkMacs + unit_macs - 1) / unit_macs, unit_macs * units,
                      std::ref(body));
}

}  // namespace minillm::attention_detail

#endif  // MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
