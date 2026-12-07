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
//   * Threads split the (row pair, KV head) units: a unit is two adjacent
//     query rows (or one, see run()) and every query head of one KV head's
//     group. A prefill has hundreds of units, but a decode step has
//     n_kv_heads of them (3 on SmolLM2) and a speculative verification pass
//     a few times that, too few to keep every thread busy however long the
//     context.
//   * So a row of at least kSplitMinKeys keys is split along its keys
//     (split-K, or flash-decoding): it is computed as consecutive splits of
//     kSplitKeys keys, each a fresh online softmax that yields a partial
//     (max, sum, unnormalized output) per head, and the partials are then
//     folded in split order (merge_split) and normalized once. Where the
//     splits are is a function of the row's key count alone — never of the
//     thread count, the number of rows in the pass, the row it is paired
//     with or where the keys live — and the fold is the same left fold in
//     the same order whoever computes the partials. When a call has fewer
//     units than threads, the splits are spread over the threads as work
//     items of their own and folded after (run_split); otherwise each
//     unit's thread computes its splits one after another, folding as it
//     goes (attend). Both do the same arithmetic on the same values, so a
//     row's output depends only on its query and its keys: it is the same at
//     any thread count, and the same in a prefill or verification pass as in
//     a one-token decode at its position.
//
//     The split changes the summation order, not just the schedule: a split
//     row is not bit for bit what the unsplit kernel would give, and rows of
//     fewer than kSplitMinKeys keys are computed exactly as before. A split
//     row sits as close to ref::attention as an unsplit one, within
//     tol::kAttention (see the measurements in tests/common/tolerances.h).
//
// Every row's result is the same bits whichever tile it is computed in.
// Each score is one 4-lane chain of multiply-adds over head_dim's whole
// 4-float vectors in order, carried from slice to slice in a per-key
// partial sum (part), then one horizontal sum, then the head_dim % 4
// trailing products; each output element is one chain over the keys in
// order. Neither depends on the slice width, on the number of heads or rows
// in the tile, or on which rows were paired. Every chain is written on f32x4
// or written out, so the auto-vectorizer finds no reduction to take on: it
// turns one into an in-order reduction whose vector part rounds each product
// but whose scalar remainder fuses the multiply-add, which made the trailing
// output elements depend on the lengths of the runs (run_weighted_sum()).
// So a prefill row is bit for bit the one-row decode at its position, and
// an odd row count, which leaves one row unpaired, changes nothing. A pair
// of split rows goes through each split together (attend_split()): the
// rows' splits are the same keys but for the second row's edge key, which
// ends its last split or is a split of its own.
//
// Where the keys live is the one other thing the two callers differ in, so
// the kernel reads them through a key source (see attend_keys()): a
// contiguous view is one run of keys per block of kKeyBlock, a paged
// sequence one run per stretch of that block lying in cache blocks that
// follow each other in the pool (paged_keys.h). The kKeyBlock blocks
// themselves are the same either way, and every score and every output
// element is accumulated over the same keys in the same order whatever the
// runs are, so a source changes where values are loaded from and nothing
// else: paged_attention computes bit for bit what ops::attention computes
// on the same keys gathered into one view. That includes split rows, whose
// splits start at multiples of kSplitKeys whatever the source.
//
// What the keys are stored as is the other thing a source decides: floats,
// or bf16 bits (std::uint16_t) for a BF16 KVCache. The slice kernels load
// either through load4() / load1(), which widen a bf16 exactly (it is the
// top half of a float: one shift per four lanes, as the BF16 matmul does),
// so everything after the load is the F32 arithmetic in the same order. A
// BF16 cache therefore gives bit for bit what an F32 cache holding the
// widened values gives, at half the bytes per key, split rows and row pairs
// included.

#ifndef MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
#define MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "minillm/runtime.h"
#include "minillm/tensor.h"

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

/// Four bf16 values as floats, exactly: each one's bits shifted into the top
/// half of a 32-bit lane.
inline f32x4 load4(const std::uint16_t* p) {
#if defined(__aarch64__)
  return std::bit_cast<f32x4>(vshll_n_u16(vld1_u16(p), 16));
#else
  using u16x4 = std::uint16_t __attribute__((vector_size(8)));
  using u32x4 = std::uint32_t __attribute__((vector_size(16)));
  u16x4 h;
  std::memcpy(&h, p, sizeof(h));
  return std::bit_cast<f32x4>(__builtin_convertvector(h, u32x4) << 16);
#endif
}

/// One stored key or value element as a float: load4() for the scalar loops.
inline float load1(const float* p) { return *p; }
inline float load1(const std::uint16_t* p) { return bf16_to_f32(*p); }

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
// and out point at the slice's first dimension. Keys and values are T:
// floats, or bf16 bits (std::uint16_t) that load4() and load1() widen
// exactly, so k_stride and v_stride count elements, not bytes.

/// The scores of one run, one slice at a time. Each score's partial sum is
/// a 4-lane vector, part[x][j0 + j], continued by every slice: the first
/// slice starts it at 0, the last folds it into s[x][j0 + j] with sum4().
/// The tile's query slices stay in registers, and each K vector is loaded
/// (and widened) once for all kRows * kHeads query vectors.
template <std::int64_t kRows, std::int64_t kHeads, std::int64_t kVecs, bool kFirst, bool kLast,
          class T>
void add_slice_scores(const float* q, std::int64_t row_stride, std::int64_t head_dim, const T* k,
                      std::int64_t k_stride, std::int64_t n, f32x4* part, float* s,
                      std::int64_t j0) {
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
    const T* kj = k + j * k_stride;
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
/// tile's output slices stay in registers, and each V vector is loaded (and
/// widened) once for all kRows * kHeads query vectors.
template <std::int64_t kRows, std::int64_t kHeads, std::int64_t kVecs, class T>
void add_slice_weighted_sum(const float* p, std::int64_t j0, const T* v, std::int64_t v_stride,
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
    const T* vj = v + j * v_stride;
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
/// the run's n keys, k_j being j * k_stride elements past k. Summed as the
/// file comment says: whole vectors through part, then the trailing
/// head_dim % 4 products in order.
template <std::int64_t kRows, std::int64_t kHeads, class T>
void run_scores(const float* q, std::int64_t row_stride, std::int64_t head_dim, const T* k,
                std::int64_t k_stride, std::int64_t n, f32x4* part, float* s, std::int64_t j0) {
  constexpr std::int64_t kQ = kRows * kHeads;
  const std::int64_t n_vecs = head_dim / 4;
  for_each_slice<kQ>(n_vecs, [&]<std::int64_t kVecs>(std::int64_t i) {
    const bool first = i == 0;
    const bool last = i + kVecs == n_vecs;
    const float* qi = q + 4 * i;
    const T* ki = k + 4 * i;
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

  // The at most 3 trailing products, written out. As a loop over them they
  // are a reduction, which release Clang vectorizes as run_weighted_sum()
  // describes, a vector part that only the loop's length keeps from running.
  const std::int64_t d0 = 4 * n_vecs;
  const std::int64_t n_tail = head_dim - d0;
  if (n_tail == 0) return;
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      const float* qx = q + r * row_stride + h * head_dim + d0;
      float* sx = s + (r * kHeads + h) * kKeyBlock + j0;
      for (std::int64_t j = 0; j < n; ++j) {
        const T* kj = k + j * k_stride + d0;
        float acc = n_vecs == 0 ? 0.0f : sx[j];
        acc += qx[0] * load1(kj);
        if (n_tail > 1) acc += qx[1] * load1(kj + 1);
        if (n_tail > 2) acc += qx[2] * load1(kj + 2);
        sx[j] = acc;
      }
    }
  }
}

/// Elements [0, n) of p, n < 4, widened as load1() widens them, in the low
/// lanes of a vector whose other lanes are 0.
template <class T>
f32x4 load_partial(const T* p, std::int64_t n) {
  f32x4 x = splat4(0.0f);
  for (std::int64_t l = 0; l < n; ++l) x[l] = load1(p + l);
  return x;
}

/// out_x += sum over j of p[x][j0 + j] * v_j for each query vector x of the
/// tile and each of the run's n values, v_j being j * v_stride elements past
/// v. Each output element is one chain over the keys in order, whatever the
/// slices.
///
/// The head_dim % 4 trailing elements too: they are one partial vector,
/// summed over the keys like a slice of one vector. As a scalar loop over
/// the keys, each element's sum was a reduction over v_j's elements v_stride
/// apart, which release Clang on arm64 vectorizes when v_stride is 1 (one KV
/// head of head_dim 1) as an in-order reduction: there it rounds each
/// product before adding it, while the loop's scalar remainder fuses the
/// multiply-add. Which keys were fused then depended on where the runs
/// ended, so a pair's second row (whose edge key is a run of its own)
/// missed its one-row decode by an ulp or a few, and a paged pass missed
/// ops::attention on the same keys gathered. A loop over vectors is not
/// vectorized again: every key's term is one multiply-add, fused wherever
/// the slices' are.
template <std::int64_t kRows, std::int64_t kHeads, class T>
void run_weighted_sum(const float* p, std::int64_t j0, const T* v, std::int64_t v_stride,
                      std::int64_t n, float* out, std::int64_t row_stride,
                      std::int64_t head_dim) {
  constexpr std::int64_t kQ = kRows * kHeads;
  const std::int64_t n_vecs = head_dim / 4;
  for_each_slice<kQ>(n_vecs, [&]<std::int64_t kVecs>(std::int64_t i) {
    add_slice_weighted_sum<kRows, kHeads, kVecs>(p, j0, v + 4 * i, v_stride, n, out + 4 * i,
                                                 row_stride, head_dim);
  });

  const std::int64_t d0 = 4 * n_vecs;
  const std::int64_t n_tail = head_dim - d0;
  if (n_tail == 0) return;
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      const float* px = p + (r * kHeads + h) * kKeyBlock + j0;
      float* ox = out + r * row_stride + h * head_dim + d0;
      f32x4 acc = load_partial(ox, n_tail);
      for (std::int64_t j = 0; j < n; ++j) {
        acc += splat4(px[j]) * load_partial(v + j * v_stride + d0, n_tail);
      }
      for (std::int64_t l = 0; l < n_tail; ++l) ox[l] = acc[l];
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
/// k + j * k_stride, its value at v + j * v_stride, stored as T: float, or
/// std::uint16_t for bf16. What ops::attention reads.
template <class T>
struct ContiguousKeys {
  const T* k;
  std::int64_t k_stride;
  const T* v;
  std::int64_t v_stride;

  /// The key source protocol attend_keys() uses: calls
  /// f(offset, k, k_stride, v, v_stride, count) for runs of consecutive keys
  /// that together cover keys [begin, begin + n) in increasing order, the
  /// run's first key being key begin + offset. k and v point at floats or at
  /// bf16 bits (std::uint16_t); a run's keys are k_stride elements apart, and
  /// its values v_stride.
  template <class F>
  void for_each_run(std::int64_t begin, std::int64_t n, F&& f) const {
    f(std::int64_t{0}, k + begin * k_stride, k_stride, v + begin * v_stride, v_stride, n);
  }
};

/// Where attend_keys() leaves a tile's partials. Row r's head h has its
/// unnormalized output at out + r * out_stride + h * head_dim (head_dim
/// floats), and its max and sum at max[r * ms_stride + h] and
/// sum[r * ms_stride + h].
struct Partial {
  float* out;
  std::int64_t out_stride;
  float* max;
  float* sum;
  std::int64_t ms_stride;
};

/// kRows adjacent query rows against keys [begin, end) of one KV head, and
/// with `edge` the last row also against key `end`, for a tile of kHeads
/// consecutive query heads of that head's group: a fresh online softmax,
/// left unnormalized. For each query vector (row r, head h) of the tile,
///
///   max  the largest scaled score over its keys
///   sum  the sum over its keys of e^(score - max)
///   out  the sum over its keys of e^(score - max) * v
///
/// out / sum is that row and head's attention over those keys alone.
///
///   q     row r's head h at r * q_stride + h * head_dim floats past q
///   keys  that KV head's keys and values: a source with for_each_run(),
///         as ContiguousKeys documents it
///   p     where the partials go; every one of them is overwritten
///
/// Rows at consecutive positions see one key more each, so a pair's second
/// row reads key `end` where the first must not: edge says whether this
/// range holds it. The rows share every key below end, and each K or V
/// vector of those is loaded once for the whole tile. The edge key goes
/// through the one-row kernels for the last row alone, after the shared
/// keys of its block, so in its place in key order. If it opens a block of
/// its own, the other row sits that block out. A run boundary inside a
/// block of kKeyBlock keys changes nothing but where the loads come from:
/// each score and each output element is still summed over the same terms
/// in the same order.
template <std::int64_t kRows, std::int64_t kHeads, class Keys>
void attend_keys(const float* q, std::int64_t q_stride, const Keys& keys, std::int64_t begin,
                 std::int64_t end, bool edge, std::int64_t head_dim, float scale,
                 const Partial& p) {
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
    std::fill_n(p.out + r * p.out_stride, kHeads * head_dim, 0.0f);
  }

  // The last row's own slice of the tile, for the edge key.
  float* const s_last = s + (kRows - 1) * kHeads * kKeyBlock;
  f32x4* const part_last = part + (kRows - 1) * kHeads * kKeyBlock;
  const float* const q_last = q + (kRows - 1) * q_stride;
  float* const out_last = p.out + (kRows - 1) * p.out_stride;

  const std::int64_t n_last = end + (edge ? 1 : 0);  // the last row's keys end here
  for (std::int64_t j0 = begin; j0 < n_last; j0 += kKeyBlock) {
    // Keys of this block that every row reads, and that the last row reads.
    // With the edge, n_tail > n_shared by the one key, end, if this block
    // holds it, and n_shared is 0 if the block holds nothing else.
    const std::int64_t n_shared = std::clamp<std::int64_t>(end - j0, 0, kKeyBlock);
    const std::int64_t n_tail = std::min(kKeyBlock, n_last - j0);
    const std::int64_t n_edge = n_tail - n_shared;

    if (n_shared > 0) {
      keys.for_each_run(j0, n_shared,
                        [&](std::int64_t jr, const auto* k, std::int64_t k_stride, const auto*,
                            std::int64_t, std::int64_t n) {
                          run_scores<kRows, kHeads>(q, q_stride, head_dim, k, k_stride, n, part,
                                                    s, jr);
                        });
    }
    if (n_edge > 0) {
      keys.for_each_run(j0 + n_shared, n_edge,
                        [&](std::int64_t jr, const auto* k, std::int64_t k_stride, const auto*,
                            std::int64_t, std::int64_t n) {
                          run_scores<1, kHeads>(q_last, q_stride, head_dim, k, k_stride, n,
                                                part_last, s_last, n_shared + jr);
                        });
    }

    for (std::int64_t r = 0; r < kRows; ++r) {
      const std::int64_t n_block = r == kRows - 1 ? n_tail : n_shared;
      if (n_block == 0) continue;
      for (std::int64_t h = 0; h < kHeads; ++h) {
        const std::int64_t x = r * kHeads + h;
        softmax_block(s + x * kKeyBlock, n_block, scale, j0 == begin, running_max[x],
                      running_sum[x], p.out + r * p.out_stride + h * head_dim, head_dim);
      }
    }

    // Unnormalized; the caller divides by the sum once every key is in.
    if (n_shared > 0) {
      keys.for_each_run(j0, n_shared,
                        [&](std::int64_t jr, const auto*, std::int64_t, const auto* v,
                            std::int64_t v_stride, std::int64_t n) {
                          run_weighted_sum<kRows, kHeads>(s, jr, v, v_stride, n, p.out,
                                                          p.out_stride, head_dim);
                        });
    }
    if (n_edge > 0) {
      keys.for_each_run(j0 + n_shared, n_edge,
                        [&](std::int64_t jr, const auto*, std::int64_t, const auto* v,
                            std::int64_t v_stride, std::int64_t n) {
                          run_weighted_sum<1, kHeads>(s_last, n_shared + jr, v, v_stride, n,
                                                      out_last, p.out_stride, head_dim);
                        });
    }
  }

  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      p.max[r * p.ms_stride + h] = running_max[r * kHeads + h];
      p.sum[r * p.ms_stride + h] = running_sum[r * kHeads + h];
    }
  }
}

/// Folds the next split's partial of one head (part_max, part_sum, part)
/// into the head's state so far (max, sum, out), both unnormalized as
/// attend_keys() leaves them: each side is rescaled to the larger of the two
/// maxima and the two are added. One of the two factors is e^0, exactly 1.
///
/// A side whose scores are all -inf (max -inf, sum 0, out 0, as
/// softmax_block leaves a split of such keys) is empty and weighs exactly 0,
/// as each of its keys does in the unsplit kernel. e^(max - m) says so
/// already unless both sides are empty: m is then -inf too, and the factors
/// would be e^(-inf + inf) = NaN, which turned the whole row NaN where the
/// unsplit kernel and ref::attention give a finite result (a row whose
/// first two splits score -inf). So an empty side's factor is 0 outright.
/// Unless m is -inf, that is the very value e^(max - m) has, so no other
/// fold changes by a bit; and a fold of empty sides stays empty (max -inf,
/// sum 0) until a split with a finite score arrives.
///
/// The fold of a row's splits is always this function applied in split
/// order, to the partials attend_keys() computed for them: attend() and
/// run_split() differ only in where the partials are kept in between.
inline void merge_split(float& max, float& sum, float* out, float part_max, float part_sum,
                        const float* part, std::int64_t head_dim) {
  constexpr float kEmpty = -std::numeric_limits<float>::infinity();
  const float m = std::max(max, part_max);
  const float a = max == kEmpty ? 0.0f : std::exp(max - m);
  const float b = part_max == kEmpty ? 0.0f : std::exp(part_max - m);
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
  /// attend(): one split's partial output for a tile, up to kMaxRows *
  /// kMaxTile * head_dim floats.
  std::vector<float> part;
  /// run_split(): where each unit's work items start, and their partials.
  std::vector<std::int64_t> first;
  std::vector<float> partials;
};

inline SplitScratch& split_scratch() {
  thread_local SplitScratch scratch;
  return scratch;
}

/// Split c of kRows adjacent query rows against one KV head, row r reading
/// keys [0, n_keys + r), for a tile of kHeads heads: attend_keys() of each
/// row's split c, into p. Requires c < n_splits(n_keys + kRows - 1), the
/// last row's split count.
///
/// Row r's split c, if it has one (c < n_splits(n_keys + r)), is keys
/// [c * kSplitKeys, split_end(c, n_splits(n_keys + r), n_keys + r)): the
/// same keys whether the row is paired or not. A pair's rows have the same
/// splits but for the edge key, n_keys: it ends the second row's last split,
/// which the rows then go through together with the edge (attend_keys()),
/// or, when n_keys is a multiple of kSplitKeys, is a split of its own that
/// the second row goes through alone. Only rows of kSplitMinKeys - 1 and
/// kSplitMinKeys keys split differently (one split against two); they go
/// through their splits a row at a time. Each row's partial is the same
/// bits either way.
template <std::int64_t kRows, std::int64_t kHeads, class Keys>
void attend_split(const float* q, std::int64_t q_stride, const Keys& keys, std::int64_t n_keys,
                  std::int64_t c, std::int64_t head_dim, float scale, const Partial& p) {
  const std::int64_t begin = c * kSplitKeys;
  const std::int64_t splits_0 = n_splits(n_keys);
  if constexpr (kRows == 1) {
    attend_keys<1, kHeads>(q, q_stride, keys, begin, split_end(c, splits_0, n_keys), false,
                           head_dim, scale, p);
  } else {
    const std::int64_t n_keys_1 = n_keys + 1;
    const std::int64_t end_1 = split_end(c, n_splits(n_keys_1), n_keys_1);
    if (c < splits_0) {
      const std::int64_t end_0 = split_end(c, splits_0, n_keys);
      if (end_1 == end_0 || end_1 == end_0 + 1) {
        attend_keys<2, kHeads>(q, q_stride, keys, begin, end_0, end_1 > end_0, head_dim, scale,
                               p);
        return;
      }
      attend_keys<1, kHeads>(q, q_stride, keys, begin, end_0, false, head_dim, scale, p);
    }
    const Partial p_1{p.out + p.out_stride, p.out_stride, p.max + p.ms_stride,
                      p.sum + p.ms_stride, p.ms_stride};
    attend_keys<1, kHeads>(q + q_stride, q_stride, keys, begin, end_1, false, head_dim, scale,
                           p_1);
  }
}

/// kRows adjacent query rows against one KV head, row r reading keys
/// [0, n_keys + r), for a tile of kHeads consecutive query heads of that
/// head's group: out is overwritten with their attention.
///
///   q, out  row r's head h at r * row_stride + h * head_dim floats past q
///           (or out)
///   keys    that KV head's keys and values (see attend_keys())
///
/// The rows' splits are computed one after another on this thread
/// (attend_split()): split 0 straight into out, every later one into
/// scratch and then folded into out by merge_split(), for each row that has
/// that split. An unsplit row is split 0 alone, normalized. run_split()
/// computes the same splits on several threads and folds them the same way.
template <std::int64_t kRows, std::int64_t kHeads, class Keys>
void attend(const float* q, float* out, std::int64_t row_stride, const Keys& keys,
            std::int64_t n_keys, std::int64_t head_dim, float scale) {
  constexpr std::int64_t kQ = kRows * kHeads;
  float row_max[kQ];
  float row_sum[kQ];
  attend_split<kRows, kHeads>(q, row_stride, keys, n_keys, 0, head_dim, scale,
                              Partial{out, row_stride, row_max, row_sum, kHeads});
  const std::int64_t splits = n_splits(n_keys + kRows - 1);  // the last row's
  if (splits > 1) {
    std::vector<float>& buffer = split_scratch().part;
    const auto part_floats = static_cast<std::size_t>(kQ * head_dim);
    if (buffer.size() < part_floats) buffer.resize(part_floats);
    float* const part = buffer.data();
    for (std::int64_t c = 1; c < splits; ++c) {
      float part_max[kQ];
      float part_sum[kQ];
      attend_split<kRows, kHeads>(q, row_stride, keys, n_keys, c, head_dim, scale,
                                  Partial{part, kHeads * head_dim, part_max, part_sum, kHeads});
      for (std::int64_t r = 0; r < kRows; ++r) {
        if (c >= n_splits(n_keys + r)) continue;  // row r has no split c
        for (std::int64_t h = 0; h < kHeads; ++h) {
          const std::int64_t x = r * kHeads + h;
          merge_split(row_max[x], row_sum[x], out + r * row_stride + h * head_dim, part_max[x],
                      part_sum[x], part + x * head_dim, head_dim);
        }
      }
    }
  }
  for (std::int64_t r = 0; r < kRows; ++r) {
    for (std::int64_t h = 0; h < kHeads; ++h) {
      normalize(out + r * row_stride + h * head_dim, row_sum[r * kHeads + h], head_dim);
    }
  }
}

/// Calls f.template operator()<tile>(h0) for each tile [h0, h0 + tile) of up
/// to kMaxTile query heads, in order, that together cover [h_begin, h_end):
/// the tiles of one GQA group. f is a lambda templated on the tile size,
/// [&]<std::int64_t kHeads>(std::int64_t h0) { ... }.
template <class F>
void for_each_tile(std::int64_t h_begin, std::int64_t h_end, const F& f) {
  static_assert(kMaxTile == 3, "instantiate every tile size");
  for (std::int64_t h0 = h_begin; h0 < h_end;) {
    const std::int64_t tile = std::min(kMaxTile, h_end - h0);
    switch (tile) {
      case 3: f.template operator()<3>(h0); break;
      case 2: f.template operator()<2>(h0); break;
      default: f.template operator()<1>(h0); break;
    }
    h0 += tile;
  }
}

/// One unit of a call: `rows` adjacent query rows from row t0 (two, or one),
/// and every query head of KV head g's group.
struct Unit {
  std::int64_t t0;
  std::int64_t rows;
  std::int64_t g;
};

/// Unit u of a call of n_tokens rows. Rows are taken in pairs from the
/// last: (n_tokens - 2, n_tokens - 1), ..., and row 0 alone if n_tokens is
/// odd (a decode step is that one row). Pairs are numbered from the last,
/// so the units with the most keys are claimed first and the cheap ones
/// even out the end. There are (n_tokens + 1) / 2 * n_kv_heads units.
inline Unit unit_at(std::int64_t u, std::int64_t n_tokens, std::int64_t n_kv_heads) {
  const std::int64_t t_hi = n_tokens - 1 - 2 * (u / n_kv_heads);
  const std::int64_t t0 = std::max<std::int64_t>(0, t_hi - 1);
  return Unit{t0, t_hi - t0 + 1, u % n_kv_heads};
}

/// run() for a call with fewer units than threads and at least one split
/// row: the work items are the units' splits rather than the units, so a
/// decode step's 3 units of 2048 keys become 24 items. Two passes over the
/// pool:
///
///   1. Item c of a unit computes split c of its rows (attend_split()) for
///      every query head of its group, into scratch. A unit whose rows are
///      all shorter than kSplitMinKeys has one item, the whole unit, which
///      writes its output directly, through attend().
///   2. Each split unit's partials are folded, row by row, in split order
///      (merge_split()) and normalized, as attend() folds them.
///
/// Arguments as run() has them; n_tokens > 0. Returns the number of work
/// items of pass 1.
template <class KeysFor>
std::int64_t run_split(const float* q, float* out, std::int64_t n_tokens,
                       std::int64_t n_q_heads, std::int64_t n_kv_heads, std::int64_t head_dim,
                       std::int64_t start_pos, float scale, const KeysFor& keys_for) {
  const std::int64_t group = n_q_heads / n_kv_heads;
  const std::int64_t row_stride = n_q_heads * head_dim;
  const std::int64_t units = (n_tokens + 1) / 2 * n_kv_heads;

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
    const Unit unit = unit_at(u, n_tokens, n_kv_heads);
    // Query row t sits at absolute position start_pos + t and may look at
    // key positions 0 .. start_pos + t inclusive.
    const std::int64_t n_keys = start_pos + unit.t0 + 1;
    const std::int64_t splits = n_splits(n_keys + unit.rows - 1);  // the last row's
    first[u] = items;
    items += splits;
    most_splits = std::max(most_splits, splits);
    total_macs += 2 * group * head_dim * (unit.rows * n_keys + unit.rows - 1);
  }
  first[units] = items;

  // Item i's partials, for row r < kMaxRows of its unit and head h of the
  // group, x = r * group + h: the output at slot + x * head_dim, the max at
  // slot_max(slot)[x], the sum at slot_sum(slot)[x]. A row without split c
  // leaves its part of item c's slot unused, as an unsplit unit's item
  // leaves the whole slot.
  const std::int64_t slot_floats = kMaxRows * group * (head_dim + 2);
  const auto partial_floats = static_cast<std::size_t>(items * slot_floats);
  if (scratch.partials.size() < partial_floats) scratch.partials.resize(partial_floats);
  float* const partials = scratch.partials.data();
  const auto slot_max = [&](float* slot) { return slot + kMaxRows * group * head_dim; };
  const auto slot_sum = [&](float* slot) { return slot + kMaxRows * group * (head_dim + 1); };

  const auto compute = [&](std::int64_t begin, std::int64_t end) {
    // The unit of item `begin`: the last u with first[u] <= begin.
    std::int64_t u = std::upper_bound(first, first + units + 1, begin) - first - 1;
    for (std::int64_t i = begin; i < end; ++i) {
      while (first[u + 1] <= i) ++u;
      const Unit unit = unit_at(u, n_tokens, n_kv_heads);
      const std::int64_t n_keys = start_pos + unit.t0 + 1;
      const std::int64_t splits = first[u + 1] - first[u];
      const std::int64_t c = i - first[u];
      const std::int64_t g = unit.g;
      const auto keys = keys_for(g);
      float* const slot = partials + i * slot_floats;
      for_each_tile(g * group, (g + 1) * group, [&]<std::int64_t kHeads>(std::int64_t h0) {
        const float* qt = q + unit.t0 * row_stride + h0 * head_dim;
        if (splits == 1) {
          float* ot = out + unit.t0 * row_stride + h0 * head_dim;
          if (unit.rows == 2) {
            attend<2, kHeads>(qt, ot, row_stride, keys, n_keys, head_dim, scale);
          } else {
            attend<1, kHeads>(qt, ot, row_stride, keys, n_keys, head_dim, scale);
          }
          return;
        }
        const std::int64_t h = h0 - g * group;  // the tile's first head within the group
        const Partial p{slot + h * head_dim, group * head_dim, slot_max(slot) + h,
                        slot_sum(slot) + h, group};
        if (unit.rows == 2) {
          attend_split<2, kHeads>(qt, row_stride, keys, n_keys, c, head_dim, scale, p);
        } else {
          attend_split<1, kHeads>(qt, row_stride, keys, n_keys, c, head_dim, scale, p);
        }
      });
    }
  };
  const std::int64_t item_macs = std::max<std::int64_t>(1, total_macs / items);
  kernel_parallel_for(items, (kMinChunkMacs + item_macs - 1) / item_macs, total_macs,
                      std::ref(compute));

  const auto fold = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t u = begin; u < end; ++u) {
      if (first[u + 1] - first[u] == 1) continue;  // written in pass 1
      const Unit unit = unit_at(u, n_tokens, n_kv_heads);
      const std::int64_t n_keys = start_pos + unit.t0 + 1;
      float* const slots = partials + first[u] * slot_floats;
      for (std::int64_t r = 0; r < unit.rows; ++r) {
        const std::int64_t splits = n_splits(n_keys + r);  // this row's
        for (std::int64_t h = 0; h < group; ++h) {
          const std::int64_t x = r * group + h;
          float* const o = out + (unit.t0 + r) * row_stride + (unit.g * group + h) * head_dim;
          std::copy_n(slots + x * head_dim, head_dim, o);
          float row_max = slot_max(slots)[x];
          float row_sum = slot_sum(slots)[x];
          for (std::int64_t c = 1; c < splits; ++c) {
            float* const slot = slots + c * slot_floats;
            merge_split(row_max, row_sum, o, slot_max(slot)[x], slot_sum(slot)[x],
                        slot + x * head_dim, head_dim);
          }
          normalize(o, row_sum, head_dim);
        }
      }
    }
  };
  const std::int64_t fold_macs =
      std::max<std::int64_t>(1, 2 * kMaxRows * group * head_dim * most_splits);
  kernel_parallel_for(units, (kMinChunkMacs + fold_macs - 1) / fold_macs, fold_macs * units,
                      std::ref(fold));
  return items;
}

/// The whole call, once the caller has validated it: out = attention of q
/// over keys [0, start_pos + t] for each query row t.
///
///   q, out    [n_tokens, n_q_heads, head_dim] F32, contiguous
///   keys_for  keys_for(g) is KV head g's key source (see ContiguousKeys)
///
/// Returns the number of work items the call was divided into over the
/// threads: its units, or, with fewer units than threads and a split row,
/// their splits (run_split()). Which it is changes no bit of out; the
/// callers ignore it, and tests read it to see that split rows are split
/// and spread over the threads, which the results alone cannot show.
template <class KeysFor>
std::int64_t run(const float* q, float* out, std::int64_t n_tokens, std::int64_t n_q_heads,
                 std::int64_t n_kv_heads, std::int64_t head_dim, std::int64_t start_pos,
                 float scale, const KeysFor& keys_for) {
  static_assert(kMaxRows == 2, "the units pair rows (unit_at())");
  const std::int64_t group = n_q_heads / n_kv_heads;
  const std::int64_t row_stride = n_q_heads * head_dim;
  const std::int64_t n_pairs = (n_tokens + 1) / 2;
  const std::int64_t units = n_pairs * n_kv_heads;
  if (units == 0) return 0;

  // Fewer units than threads leaves threads idle, unless the long rows are
  // spread over them split by split. Which path runs changes nothing in the
  // result (see the top of this file), so it may depend on the thread count.
  // The last row has the most keys.
  if (units < num_threads() && n_splits(start_pos + n_tokens) > 1) {
    return run_split(q, out, n_tokens, n_q_heads, n_kv_heads, head_dim, start_pos, scale,
                     keys_for);
  }

  // Unit u is a row pair (or row 0 alone) and every query head of one KV
  // head's group, as unit_at() numbers them.
  const auto body = [&](std::int64_t begin, std::int64_t end) {
    for (std::int64_t u = begin; u < end; ++u) {
      const Unit unit = unit_at(u, n_tokens, n_kv_heads);
      // Query row t sits at absolute position start_pos + t and may look at
      // key positions 0 .. start_pos + t inclusive.
      const std::int64_t n_keys = start_pos + unit.t0 + 1;

      // Query heads g * group .. (g + 1) * group - 1 read KV head g.
      const std::int64_t g = unit.g;
      const auto keys = keys_for(g);
      for_each_tile(g * group, (g + 1) * group, [&]<std::int64_t kHeads>(std::int64_t h0) {
        const float* qt = q + unit.t0 * row_stride + h0 * head_dim;
        float* ot = out + unit.t0 * row_stride + h0 * head_dim;
        if (unit.rows == 2) {
          attend<2, kHeads>(qt, ot, row_stride, keys, n_keys, head_dim, scale);
        } else {
          attend<1, kHeads>(qt, ot, row_stride, keys, n_keys, head_dim, scale);
        }
      });
    }
  };
  // Multiply-adds per unit, for rows of average length: q·k and p·v.
  const std::int64_t rows = std::min(kMaxRows, n_tokens);
  const std::int64_t unit_macs = std::max<std::int64_t>(
      1, 2 * rows * group * head_dim * (start_pos + (n_tokens + 1) / 2));
  kernel_parallel_for(units, (kMinChunkMacs + unit_macs - 1) / unit_macs, unit_macs * units,
                      std::ref(body));
  return units;
}

}  // namespace minillm::attention_detail

#endif  // MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
