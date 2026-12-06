// The attention kernel, shared by ops::attention (attention.cpp) and
// paged_attention (paged_attention.cpp). Private to src/attention/.
//
// Causal grouped-query attention in one pass over the keys, with an online
// softmax (the flash-attention recurrence, on a CPU):
//
//   * Keys are visited in blocks of kKeyBlock. A head's scores for one block
//     live on the stack; its running max and running sum are updated once
//     per block, and the output accumulated so far is rescaled only when the
//     max grows. The kernel therefore never allocates and has no length
//     limit.
//   * The query heads that share a KV head (one GQA group) are processed as
//     tiles of up to kMaxTile heads, and up to kMaxRows adjacent query rows
//     of a prefill go through the keys together, so every K or V vector
//     loaded is used by every head of every row of the tile: 3 heads x 2
//     rows = 6 query vectors per load for SmolLM2. Loads, not multiplies,
//     were what bound this kernel: a tile of three heads ran close to three
//     times the heads per cycle of one head at a time. A second row halves
//     the K and V loads per query vector again.
//   * The inner loops keep their working set in registers: the tile's query
//     slices while scoring a block of keys, its output slices while summing
//     the block's V rows. Accumulating the output in memory instead makes
//     every key wait on the previous key's stores. A slice is as wide as the
//     registers allow (slice_vecs()): 32 floats for up to 3 query vectors,
//     16 for the 4 or 6 of a two-row tile.
//   * Arithmetic is spelled out on 4-float vectors (f32x4), the softmax's
//     max, exp and sum included. Left to itself the auto-vectorizer builds
//     the dot products out of 2-wide operations and cannot vectorize the
//     reductions at all without -ffast-math, which this file does not need:
//     every reassociation is written out explicitly.
//   * Threads split the (row pair, KV head) units. Each unit's output rows
//     are computed start to finish by one thread, exactly as on one thread,
//     so the result does not depend on the thread count.
//
// Every row's result is the same bits whichever tile it is computed in.
// Each score is one 4-lane chain of multiply-adds over head_dim's whole
// 4-float vectors in order, carried from slice to slice in a per-key
// partial sum (part), then one horizontal sum, then the head_dim % 4
// trailing products; each output element is one chain over the keys in
// order. Neither depends on the slice width, on the number of heads or rows
// in the tile, or on which rows were paired. So a prefill row is bit for bit
// the one-row decode at its position, and an odd row count, which leaves
// one row unpaired, changes nothing.
//
// Where the keys live is the one other thing the two callers differ in, so
// the kernel reads them through a key source (see attend()): a contiguous
// view is one run of keys per block of kKeyBlock, a paged sequence one run
// per stretch of that block lying in cache blocks that follow each other in
// the pool (paged_keys.h). The kKeyBlock blocks themselves are the same
// either way, and every score and every output element is accumulated over
// the same keys in the same order whatever the runs are, so a source
// changes where values are loaded from and nothing else: paged_attention
// computes bit for bit what ops::attention computes on the same keys
// gathered into one view.

#ifndef MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
#define MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>

#include "minillm/runtime.h"

namespace minillm::attention_detail {

/// Smallest share of a call worth handing to another thread, in multiply-adds.
inline constexpr std::int64_t kMinChunkMacs = std::int64_t{1} << 13;

/// Keys per block. One block's scores and partial sums for a tile sit on the
/// stack.
inline constexpr std::int64_t kKeyBlock = 128;
/// Query heads per tile. SmolLM2's GQA group is exactly 3; a larger group
/// takes several tiles.
inline constexpr std::int64_t kMaxTile = 3;
/// Adjacent query rows per tile. Two rows of three heads are 6 query
/// vectors, and 6 slices of 16 floats are 24 registers, as many as 3 slices
/// of 32 floats; with 6 accumulators and a K or V vector that is 31 of
/// NEON's 32. (x86-64's 16 SSE registers spill either way, as before.)
inline constexpr std::int64_t kMaxRows = 2;

/// 4-float vectors per slice for a tile of n_q query vectors (rows x heads):
/// the tile's query or output slices take n_q * slice_vecs(n_q) <= 24
/// registers. head_dim / 4 % slice_vecs trailing vectors take narrower
/// slices of 4 and 1 vectors (see for_each_slice()).
constexpr std::int64_t slice_vecs(std::int64_t n_q) { return n_q <= 3 ? 8 : 4; }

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

// --- The slice kernels ------------------------------------------------------
//
// A tile is kRows adjacent query rows of kHeads consecutive query heads.
// Query vector x = r * kHeads + h is row r's head h: q + r * row_stride +
// h * head_dim (and the same offsets into out), and its scores, weights and
// partial sums for the block are rows x of s and part, kKeyBlock entries
// each. A slice kernel handles kVecs 4-float vectors of head_dim for the n
// keys of one run, the run's first key being entry j0 of the block; q, k, v
// and out point at the slice's first dimension.

/// The scores of one run, one slice at a time. Each score's partial sum is
/// a 4-lane vector, part[x][j0 + j], continued by every slice: the first
/// slice starts it at 0, the last folds it into s[x][j0 + j] with sum4().
/// The tile's query slices stay in registers, and each K vector is loaded
/// once for all kRows * kHeads query vectors.
template <std::int64_t kRows, std::int64_t kHeads, std::int64_t kVecs, bool kFirst, bool kLast>
void add_slice_scores(const float* q, std::int64_t row_stride, std::int64_t head_dim,
                      const float* k, std::int64_t k_stride, std::int64_t n, f32x4* part,
                      float* s, std::int64_t j0) {
  constexpr std::int64_t kQ = kRows * kHeads;
  f32x4 qv[kQ][kVecs];
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      for (std::int64_t i = 0; i < kVecs; ++i) {
        qv[r * kHeads + h][i] = load4(q + r * row_stride + h * head_dim + 4 * i);
      }
    }
  }

  for (std::int64_t j = 0; j < n; ++j) {
    const float* kj = k + j * k_stride;
    f32x4 acc[kQ];
    for (std::int64_t x = 0; x < kQ; ++x) {
      acc[x] = kFirst ? splat4(0.0f) : part[x * kKeyBlock + j0 + j];
    }
    for (std::int64_t i = 0; i < kVecs; ++i) {
      const f32x4 kv = load4(kj + 4 * i);
      for (std::int64_t x = 0; x < kQ; ++x) acc[x] += qv[x][i] * kv;
    }
    for (std::int64_t x = 0; x < kQ; ++x) {
      if constexpr (kLast) {
        s[x * kKeyBlock + j0 + j] = sum4(acc[x]);
      } else {
        part[x * kKeyBlock + j0 + j] = acc[x];
      }
    }
  }
}

/// out_x[0:4 * kVecs] += sum over j of p[x][j0 + j] * v_j[0:4 * kVecs] for
/// each query vector x of the tile and each of the run's n values. The
/// tile's output slices stay in registers, and each V vector is loaded once
/// for all kRows * kHeads query vectors.
template <std::int64_t kRows, std::int64_t kHeads, std::int64_t kVecs>
void add_slice_weighted_sum(const float* p, std::int64_t j0, const float* v, std::int64_t v_stride,
                            std::int64_t n, float* out, std::int64_t row_stride,
                            std::int64_t head_dim) {
  constexpr std::int64_t kQ = kRows * kHeads;
  f32x4 acc[kQ][kVecs];
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      for (std::int64_t i = 0; i < kVecs; ++i) {
        acc[r * kHeads + h][i] = load4(out + r * row_stride + h * head_dim + 4 * i);
      }
    }
  }

  for (std::int64_t j = 0; j < n; ++j) {
    const float* vj = v + j * v_stride;
    f32x4 pj[kQ];
    for (std::int64_t x = 0; x < kQ; ++x) pj[x] = splat4(p[x * kKeyBlock + j0 + j]);
    for (std::int64_t i = 0; i < kVecs; ++i) {
      const f32x4 vv = load4(vj + 4 * i);
      for (std::int64_t x = 0; x < kQ; ++x) acc[x][i] += pj[x] * vv;
    }
  }

  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      for (std::int64_t i = 0; i < kVecs; ++i) {
        store4(out + r * row_stride + h * head_dim + 4 * i, acc[r * kHeads + h][i]);
      }
    }
  }
}

/// Calls f.template operator()<kVecs>(i) for slices that cover head_dim's
/// n_vecs whole 4-float vectors in order, slice i..i + kVecs: as many of
/// slice_vecs(kQ) vectors as fit, then of 4, then single vectors.
template <std::int64_t kQ, class F>
void for_each_slice(std::int64_t n_vecs, F&& f) {
  constexpr std::int64_t kVecs = slice_vecs(kQ);
  std::int64_t i = 0;
  for (; i + kVecs <= n_vecs; i += kVecs) f.template operator()<kVecs>(i);
  if constexpr (kVecs > 4) {
    for (; i + 4 <= n_vecs; i += 4) f.template operator()<4>(i);
  }
  for (; i < n_vecs; ++i) f.template operator()<1>(i);
}

/// s[x][j0 + j] = q_x . k_j for each query vector x of the tile and each of
/// the run's n keys, k_j being j * k_stride floats past k. Summed as the
/// file comment says: whole vectors through part, then the trailing
/// head_dim % 4 products in order.
template <std::int64_t kRows, std::int64_t kHeads>
void run_scores(const float* q, std::int64_t row_stride, std::int64_t head_dim, const float* k,
                std::int64_t k_stride, std::int64_t n, f32x4* part, float* s, std::int64_t j0) {
  constexpr std::int64_t kQ = kRows * kHeads;
  const std::int64_t n_vecs = head_dim / 4;
  for_each_slice<kQ>(n_vecs, [&]<std::int64_t kVecs>(std::int64_t i) {
    const bool first = i == 0;
    const bool last = i + kVecs == n_vecs;
    const float* qi = q + 4 * i;
    const float* ki = k + 4 * i;
    if (first && last) {
      add_slice_scores<kRows, kHeads, kVecs, true, true>(qi, row_stride, head_dim, ki, k_stride,
                                                         n, part, s, j0);
    } else if (first) {
      add_slice_scores<kRows, kHeads, kVecs, true, false>(qi, row_stride, head_dim, ki, k_stride,
                                                          n, part, s, j0);
    } else if (last) {
      add_slice_scores<kRows, kHeads, kVecs, false, true>(qi, row_stride, head_dim, ki, k_stride,
                                                          n, part, s, j0);
    } else {
      add_slice_scores<kRows, kHeads, kVecs, false, false>(qi, row_stride, head_dim, ki,
                                                           k_stride, n, part, s, j0);
    }
  });

  const std::int64_t d0 = 4 * n_vecs;
  if (d0 == head_dim) return;
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      const float* qx = q + r * row_stride + h * head_dim;
      float* sx = s + (r * kHeads + h) * kKeyBlock + j0;
      for (std::int64_t j = 0; j < n; ++j) {
        const float* kj = k + j * k_stride;
        float acc = n_vecs == 0 ? 0.0f : sx[j];
        for (std::int64_t d = d0; d < head_dim; ++d) acc += qx[d] * kj[d];
        sx[j] = acc;
      }
    }
  }
}

/// out_x += sum over j of p[x][j0 + j] * v_j for each query vector x of the
/// tile and each of the run's n values, v_j being j * v_stride floats past
/// v. Each output element is one chain over the keys in order, whatever the
/// slices.
template <std::int64_t kRows, std::int64_t kHeads>
void run_weighted_sum(const float* p, std::int64_t j0, const float* v, std::int64_t v_stride,
                      std::int64_t n, float* out, std::int64_t row_stride,
                      std::int64_t head_dim) {
  constexpr std::int64_t kQ = kRows * kHeads;
  const std::int64_t n_vecs = head_dim / 4;
  for_each_slice<kQ>(n_vecs, [&]<std::int64_t kVecs>(std::int64_t i) {
    add_slice_weighted_sum<kRows, kHeads, kVecs>(p, j0, v + 4 * i, v_stride, n, out + 4 * i,
                                                 row_stride, head_dim);
  });

  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      const float* px = p + (r * kHeads + h) * kKeyBlock + j0;
      float* ox = out + r * row_stride + h * head_dim;
      for (std::int64_t d = 4 * n_vecs; d < head_dim; ++d) {
        float acc = ox[d];
        for (std::int64_t j = 0; j < n; ++j) acc += px[j] * v[j * v_stride + d];
        ox[d] = acc;
      }
    }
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
  //
  // While every score so far is -inf, so is the running max, and s - m would
  // be -inf - -inf = NaN, a weight no later block can wash out. Weighing
  // against 0 then gives those scores exactly 0, as a -inf score next to a
  // finite one gets; a NaN score stays NaN. A finite running max is used as
  // is, so finite scores are weighed exactly as before.
  const float m = running_max == -std::numeric_limits<float>::infinity() ? 0.0f : running_max;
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

  /// The key source protocol attend() uses: calls
  /// f(offset, k, k_stride, v, v_stride, count) for runs of consecutive keys
  /// that together cover keys [begin, begin + n) in increasing order, the
  /// run's first key being key begin + offset. A run's keys are k_stride
  /// floats apart, and its values v_stride.
  template <class F>
  void for_each_run(std::int64_t begin, std::int64_t n, F&& f) const {
    f(std::int64_t{0}, k + begin * k_stride, k_stride, v + begin * v_stride, v_stride, n);
  }
};

/// kRows adjacent query rows against one KV head, for a tile of kHeads
/// consecutive query heads of that head's group. Row r reads keys
/// [0, n_keys + r): the rows sit at consecutive positions, so the causal
/// edge moves by one key per row.
///
///   q, out      row r's head h at r * row_stride + h * head_dim floats past
///               q (or out); out is overwritten
///   keys        that KV head's keys and values: a source with
///               for_each_run(), as ContiguousKeys documents it
///
/// The rows share every key below n_keys, and each K or V vector of those is
/// loaded once for the whole tile. Key n_keys, the last one row 1 reads, is
/// the one key row 0 must not: it goes through the one-row kernels for row 1
/// alone, after the shared keys of its block, so in its place in key order.
/// If it opens a block of its own, row 0 sits that block out. A run boundary
/// inside a block of kKeyBlock keys changes nothing but where the loads come
/// from: each score and each output element is still summed over the same
/// terms in the same order.
template <std::int64_t kRows, std::int64_t kHeads, class Keys>
void attend(const float* q, float* out, std::int64_t row_stride, const Keys& keys,
            std::int64_t n_keys, std::int64_t head_dim, float scale) {
  static_assert(kRows == 1 || kRows == 2, "the causal edge below handles one or two rows");
  constexpr std::int64_t kQ = kRows * kHeads;
  float s[kQ * kKeyBlock];
  f32x4 part[kQ * kKeyBlock];
  float running_max[kQ];
  float running_sum[kQ];
  for (std::int64_t x = 0; x < kQ; ++x) {
    running_max[x] = -std::numeric_limits<float>::infinity();
    running_sum[x] = 0.0f;
  }
  for (std::int64_t r = 0; r < kRows; ++r) {
    std::fill_n(out + r * row_stride, kHeads * head_dim, 0.0f);
  }

  const std::int64_t n_last = n_keys + kRows - 1;  // keys of the tile's last row
  for (std::int64_t j0 = 0; j0 < n_last; j0 += kKeyBlock) {
    // Keys of this block that every row reads, and that the last row reads.
    // With two rows, n_tail > n_shared by the one key, n_keys, if this block
    // holds it, and n_shared is 0 if the block holds nothing else.
    const std::int64_t n_shared = std::clamp<std::int64_t>(n_keys - j0, 0, kKeyBlock);
    const std::int64_t n_tail = std::min(kKeyBlock, n_last - j0);
    // The last row's own slice of the tile, for the edge key. Used only when
    // kRows > 1.
    [[maybe_unused]] const std::int64_t n_edge = n_tail - n_shared;
    [[maybe_unused]] float* const s_last = s + (kRows - 1) * kHeads * kKeyBlock;
    [[maybe_unused]] f32x4* const part_last = part + (kRows - 1) * kHeads * kKeyBlock;
    [[maybe_unused]] const float* const q_last = q + (kRows - 1) * row_stride;
    [[maybe_unused]] float* const out_last = out + (kRows - 1) * row_stride;

    if (n_shared > 0) {
      keys.for_each_run(j0, n_shared,
                        [&](std::int64_t jr, const float* k, std::int64_t k_stride, const float*,
                            std::int64_t, std::int64_t n) {
                          run_scores<kRows, kHeads>(q, row_stride, head_dim, k, k_stride, n, part,
                                                    s, jr);
                        });
    }
    if constexpr (kRows > 1) {
      if (n_edge > 0) {
        keys.for_each_run(j0 + n_shared, n_edge,
                          [&](std::int64_t jr, const float* k, std::int64_t k_stride,
                              const float*, std::int64_t, std::int64_t n) {
                            run_scores<1, kHeads>(q_last, row_stride, head_dim, k, k_stride, n,
                                                  part_last, s_last, n_shared + jr);
                          });
      }
    }

    for (std::int64_t r = 0; r < kRows; ++r) {
      const std::int64_t n_block = r == kRows - 1 ? n_tail : n_shared;
      if (n_block == 0) continue;
      for (std::int64_t h = 0; h < kHeads; ++h) {
        const std::int64_t x = r * kHeads + h;
        softmax_block(s + x * kKeyBlock, n_block, scale, j0 == 0, running_max[x],
                      running_sum[x], out + r * row_stride + h * head_dim, head_dim);
      }
    }

    // Unnormalized; divided by the running sum once all blocks are in.
    if (n_shared > 0) {
      keys.for_each_run(j0, n_shared,
                        [&](std::int64_t jr, const float*, std::int64_t, const float* v,
                            std::int64_t v_stride, std::int64_t n) {
                          run_weighted_sum<kRows, kHeads>(s, jr, v, v_stride, n, out, row_stride,
                                                          head_dim);
                        });
    }
    if constexpr (kRows > 1) {
      if (n_edge > 0) {
        keys.for_each_run(j0 + n_shared, n_edge,
                          [&](std::int64_t jr, const float*, std::int64_t, const float* v,
                              std::int64_t v_stride, std::int64_t n) {
                            run_weighted_sum<1, kHeads>(s_last, n_shared + jr, v, v_stride, n,
                                                        out_last, row_stride, head_dim);
                          });
      }
    }
  }

  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      float* oh = out + r * row_stride + h * head_dim;
      const float sum = running_sum[r * kHeads + h];
      for (std::int64_t d = 0; d < head_dim; ++d) oh[d] /= sum;
    }
  }
}

/// attend() for a tile of `tile` heads, 1 <= tile <= kMaxTile.
template <std::int64_t kRows, class Keys>
void attend_tile(std::int64_t tile, const float* q, float* out, std::int64_t row_stride,
                 const Keys& keys, std::int64_t n_keys, std::int64_t head_dim, float scale) {
  static_assert(kMaxTile == 3, "instantiate attend<> for every tile size");
  switch (tile) {
    case 3: attend<kRows, 3>(q, out, row_stride, keys, n_keys, head_dim, scale); break;
    case 2: attend<kRows, 2>(q, out, row_stride, keys, n_keys, head_dim, scale); break;
    default: attend<kRows, 1>(q, out, row_stride, keys, n_keys, head_dim, scale); break;
  }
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
  static_assert(kMaxRows == 2, "the units below pair rows");
  const std::int64_t group = n_q_heads / n_kv_heads;
  const std::int64_t row_stride = n_q_heads * head_dim;
  // Rows are taken in pairs from the last: (n_tokens - 1, n_tokens - 2), ...,
  // and row 0 alone if n_tokens is odd (a decode step is that one row).
  const std::int64_t n_pairs = (n_tokens + 1) / 2;

  // Unit u is one (row pair, KV head): every query head of that KV head's
  // group, for those rows. Pairs are numbered from the last, so the units
  // with the most keys are claimed first and the cheap ones even out the
  // end.
  const auto body = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t u = begin; u < end; ++u) {
      const std::int64_t t_hi = n_tokens - 1 - 2 * (u / n_kv_heads);
      const std::int64_t g = u % n_kv_heads;
      const std::int64_t t0 = std::max<std::int64_t>(0, t_hi - 1);
      // Query row t sits at absolute position start_pos + t and may look at
      // key positions 0 .. start_pos + t inclusive.
      const std::int64_t n_keys = start_pos + t0 + 1;

      // Query heads g * group .. (g + 1) * group - 1 read KV head g.
      const auto keys = keys_for(g);
      const std::int64_t h_end = (g + 1) * group;
      for (std::int64_t h0 = g * group; h0 < h_end;) {
        const std::int64_t tile = std::min(kMaxTile, h_end - h0);
        const float* qt = q + t0 * row_stride + h0 * head_dim;
        float* ot = out + t0 * row_stride + h0 * head_dim;
        if (t_hi > t0) {
          attend_tile<2>(tile, qt, ot, row_stride, keys, n_keys, head_dim, scale);
        } else {
          attend_tile<1>(tile, qt, ot, row_stride, keys, n_keys, head_dim, scale);
        }
        h0 += tile;
      }
    }
  };
  // Multiply-adds per unit, for rows of average length: q·k and p·v.
  const std::int64_t rows = std::min(kMaxRows, n_tokens);
  const std::int64_t unit_macs = std::max<std::int64_t>(
      1, 2 * rows * group * head_dim * (start_pos + (n_tokens + 1) / 2));
  kernel_parallel_for(n_pairs * n_kv_heads, (kMinChunkMacs + unit_macs - 1) / unit_macs,
                      unit_macs * n_pairs * n_kv_heads, std::ref(body));
}

}  // namespace minillm::attention_detail

#endif  // MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
