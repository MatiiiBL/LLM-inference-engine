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
//   * Threads split the (query row, KV head) pairs. Each pair's output rows
//     are computed start to finish by one thread, exactly as on one thread,
//     so the result does not depend on the thread count.
//
// Where the keys live is the one thing the two callers differ in, so the
// kernel reads them through a key source (see attend()): a contiguous view
// is one run of keys per block of kKeyBlock, a paged sequence one run per
// cache block that the kKeyBlock block overlaps. The kKeyBlock blocks
// themselves are the same either way, and every score and every output
// element is accumulated over the same keys in the same order whatever the
// runs are, so a source changes where values are loaded from and nothing
// else: paged_attention computes bit for bit what ops::attention computes
// on the same keys gathered into one view.
//
// What the keys are stored as is the other thing a source decides: floats,
// or bf16 bits (std::uint16_t) for a BF16 KVCache. The slice kernels load
// either through load4() / load1(), which widen a bf16 exactly (it is the
// top half of a float: one shift per four lanes, as the BF16 matmul does),
// so everything after the load is the F32 arithmetic in the same order. A
// BF16 cache therefore gives bit for bit what an F32 cache holding the
// widened values gives, at half the bytes per key.

#ifndef MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
#define MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "minillm/runtime.h"
#include "minillm/tensor.h"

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

/// One block's scores for a tile: s[h][j] for head h of the tile, key j of
/// the block.
template <std::int64_t kHeads>
using Scores = float[kHeads][kKeyBlock];

/// s[h][j0 + j] += dot(q_h[0:kSlice], k_j[0:kSlice]) for each head h of the
/// tile and each of n keys. q_h is h * head_dim floats past q and k_j is
/// j * k_stride elements past k, which are floats or bf16 bits (T). The
/// tile's query slices stay in registers, and each K vector is loaded (and
/// widened) once for all kHeads heads.
template <std::int64_t kHeads, class T>
void add_slice_scores(const float* q, std::int64_t head_dim, const T* k, std::int64_t k_stride,
                      std::int64_t n, Scores<kHeads>& s, std::int64_t j0) {
  constexpr std::int64_t kVecs = kSlice / 4;
  f32x4 qv[kHeads][kVecs];
  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t i = 0; i < kVecs; ++i) qv[h][i] = load4(q + h * head_dim + 4 * i);
  }

  for (std::int64_t j = 0; j < n; ++j) {
    const T* kj = k + j * k_stride;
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
/// past out and v_j j * v_stride elements (floats or bf16 bits, T) past v.
/// The tile's output slices stay in registers, and each V vector is loaded
/// (and widened) once for all heads.
template <std::int64_t kHeads, class T>
void add_slice_weighted_sum(const Scores<kHeads>& p, std::int64_t j0, const T* v,
                            std::int64_t v_stride, std::int64_t n, float* out,
                            std::int64_t head_dim) {
  constexpr std::int64_t kVecs = kSlice / 4;
  f32x4 acc[kHeads][kVecs];
  for (std::int64_t h = 0; h < kHeads; ++h) {
    for (std::int64_t i = 0; i < kVecs; ++i) acc[h][i] = load4(out + h * head_dim + 4 * i);
  }

  for (std::int64_t j = 0; j < n; ++j) {
    const T* vj = v + j * v_stride;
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
/// k + j * k_stride, its value at v + j * v_stride, stored as T: float, or
/// std::uint16_t for bf16. What ops::attention reads.
template <class T>
struct ContiguousKeys {
  const T* k;
  std::int64_t k_stride;
  const T* v;
  std::int64_t v_stride;

  /// The key source protocol attend() uses: calls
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

/// One query token against keys [0, n_keys) of one KV head, for a tile of
/// kHeads consecutive query heads of that head's group.
///
///   q, out  kHeads rows of head_dim floats, contiguous; out is overwritten
///   keys    that KV head's keys and values: a source with for_each_run(),
///           as ContiguousKeys documents it
///
/// A run boundary inside a block of kKeyBlock keys changes nothing but where
/// the loads come from: each score and each output element is still summed
/// over the same terms in the same order.
template <std::int64_t kHeads, class Keys>
void attend(const float* q, float* out, const Keys& keys, std::int64_t n_keys,
            std::int64_t head_dim, float scale) {
  Scores<kHeads> s;
  float running_max[kHeads];
  float running_sum[kHeads];
  for (std::int64_t h = 0; h < kHeads; ++h) {
    running_max[h] = -std::numeric_limits<float>::infinity();
    running_sum[h] = 0.0f;
  }
  std::fill_n(out, kHeads * head_dim, 0.0f);
  const std::int64_t sliced = head_dim - head_dim % kSlice;

  for (std::int64_t j0 = 0; j0 < n_keys; j0 += kKeyBlock) {
    const std::int64_t n_block = std::min(kKeyBlock, n_keys - j0);

    for (std::int64_t h = 0; h < kHeads; ++h) std::fill_n(s[h], n_block, 0.0f);
    keys.for_each_run(j0, n_block,
                      [&](std::int64_t jr, const auto* k, std::int64_t k_stride, const auto*,
                          std::int64_t, std::int64_t n) {
                        for (std::int64_t d = 0; d < sliced; d += kSlice) {
                          add_slice_scores<kHeads>(q + d, head_dim, k + d, k_stride, n, s, jr);
                        }
                        for (std::int64_t d = sliced; d < head_dim; ++d) {
                          for (std::int64_t h = 0; h < kHeads; ++h) {
                            for (std::int64_t j = 0; j < n; ++j) {
                              s[h][jr + j] += q[h * head_dim + d] * load1(k + j * k_stride + d);
                            }
                          }
                        }
                      });

    for (std::int64_t h = 0; h < kHeads; ++h) {
      softmax_block(s[h], n_block, scale, j0 == 0, running_max[h], running_sum[h],
                    out + h * head_dim, head_dim);
    }

    // Unnormalized; divided by the running sum once all blocks are in.
    keys.for_each_run(j0, n_block,
                      [&](std::int64_t jr, const auto*, std::int64_t, const auto* v,
                          std::int64_t v_stride, std::int64_t n) {
                        for (std::int64_t d = 0; d < sliced; d += kSlice) {
                          add_slice_weighted_sum<kHeads>(s, jr, v + d, v_stride, n, out + d,
                                                         head_dim);
                        }
                        for (std::int64_t d = sliced; d < head_dim; ++d) {
                          for (std::int64_t h = 0; h < kHeads; ++h) {
                            float acc = out[h * head_dim + d];
                            for (std::int64_t j = 0; j < n; ++j) {
                              acc += s[h][jr + j] * load1(v + j * v_stride + d);
                            }
                            out[h * head_dim + d] = acc;
                          }
                        }
                      });
  }

  for (std::int64_t h = 0; h < kHeads; ++h) {
    float* oh = out + h * head_dim;
    for (std::int64_t d = 0; d < head_dim; ++d) oh[d] /= running_sum[h];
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
  const std::int64_t group = n_q_heads / n_kv_heads;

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
      const std::int64_t h_end = (g + 1) * group;
      for (std::int64_t h0 = g * group; h0 < h_end;) {
        const std::int64_t tile = std::min(kMaxTile, h_end - h0);
        const float* qt = q + (t * n_q_heads + h0) * head_dim;
        float* ot = out + (t * n_q_heads + h0) * head_dim;
        static_assert(kMaxTile == 3, "instantiate attend<> for every tile size");
        switch (tile) {
          case 3: attend<3>(qt, ot, keys, n_keys, head_dim, scale); break;
          case 2: attend<2>(qt, ot, keys, n_keys, head_dim, scale); break;
          default: attend<1>(qt, ot, keys, n_keys, head_dim, scale); break;
        }
        h0 += tile;
      }
    }
  };
  // Multiply-adds per unit, for a row of average length: q·k and p·v.
  const std::int64_t unit_macs =
      std::max<std::int64_t>(1, 2 * group * head_dim * (start_pos + (n_tokens + 1) / 2));
  kernel_parallel_for(n_tokens * n_kv_heads, (kMinChunkMacs + unit_macs - 1) / unit_macs,
                      unit_macs * n_tokens * n_kv_heads, std::ref(body));
}

}  // namespace minillm::attention_detail

#endif  // MINILLM_SRC_ATTENTION_ATTENTION_KERNEL_H
