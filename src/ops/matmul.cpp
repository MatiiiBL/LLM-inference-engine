// ops::matmul — owned by workflow 04.
//
// out = x · Wᵀ, with W stored [n, k] exactly as the checkpoint has it. Row j
// of W is contiguous, so every output element is a dot product of two
// contiguous rows of length k.
//
// The kernel is a register tile: MR rows of x against NR rows of W, keeping
// MR * NR four-lane accumulators that run along k, reduced horizontally once
// at the end. Each x vector loaded is reused NR times and each W vector MR
// times. The loop nest walks W one NR-row panel at a time and sweeps every
// row block of x across it, so the panel (NR * k floats, 9-25 KB here) stays
// in L1 and W is streamed from memory exactly once per call.
//
// NR = 4 is a measurement, not a guess. At m = 1 (decode) the kernel is a
// matrix-vector product bound by streaming W, and on an M4 P-core walking 2-4
// W rows at once streams at ~52 GB/s (85% of a plain sequential read) while
// 8 or 16 rows at once drop to ~22 GB/s: the hardware prefetcher stops
// keeping up with that many concurrent streams. MR = 4 makes the m = 8 tile
// 16 accumulators, which covers FMA latency without spilling.
//
// Lanes and accumulator sets reassociate the sum relative to ref::matmul's
// source order; ops.h allows that and tol::kMatmul is sized for it.
//
// A Q8_0 W (see the section near the end) reuses the same tile: each NR-row
// panel is dequantized into an fp32 scratch panel once and then multiplied
// exactly as an F32 W would be, except at m = 1 on AArch64, where a fused
// kernel converts the int8 weights on the fly instead.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "minillm/ops.h"
#include "minillm/runtime.h"

namespace minillm::ops {
namespace {

[[noreturn]] void fail(const std::string& message) {
  throw std::invalid_argument("ops::matmul: " + message);
}

void require_matrix(const char* name, const Tensor& t, bool q8_0_ok = false) {
  if (t.dtype() != DType::F32 && !(q8_0_ok && t.dtype() == DType::Q8_0)) {
    fail(std::string(name) + " must be f32" + (q8_0_ok ? " or q8_0" : "") + ", got " +
         t.to_string());
  }
  if (!t.is_contiguous()) fail(std::string(name) + " must be contiguous, got " + t.to_string());
  if (t.ndim() != 2) fail(std::string(name) + " must have rank 2, got " + t.to_string());
}

void require_dim(const char* name, const Tensor& t, int dim, std::int64_t expected,
                 const char* what) {
  if (t.shape()[dim] != expected) {
    fail(std::string(name) + " dimension " + std::to_string(dim) + " is " +
         std::to_string(t.shape()[dim]) + ", expected " + std::to_string(expected) + " (" +
         what + ")");
  }
}

// Four float lanes. NEON on AArch64 (where it is always present); elsewhere a
// plain struct with the same operations, which the compiler vectorizes as far
// as the target allows. The kernel below is written once against these.
#if defined(__aarch64__)
using Vec = float32x4_t;
inline Vec vec_zero() { return vdupq_n_f32(0.0f); }
inline Vec vec_load(const float* p) { return vld1q_f32(p); }
inline Vec vec_fma(Vec acc, Vec a, Vec b) { return vfmaq_f32(acc, a, b); }
inline Vec vec_add(Vec a, Vec b) { return vaddq_f32(a, b); }
inline float vec_sum(Vec v) { return vaddvq_f32(v); }
#else
struct Vec {
  float lane[4];
};
inline Vec vec_zero() { return Vec{}; }
inline Vec vec_load(const float* p) { return Vec{{p[0], p[1], p[2], p[3]}}; }
inline Vec vec_fma(Vec acc, Vec a, Vec b) {
  for (int l = 0; l < 4; ++l) acc.lane[l] += a.lane[l] * b.lane[l];
  return acc;
}
inline Vec vec_add(Vec a, Vec b) {
  for (int l = 0; l < 4; ++l) a.lane[l] += b.lane[l];
  return a;
}
inline float vec_sum(Vec v) { return (v.lane[0] + v.lane[1]) + (v.lane[2] + v.lane[3]); }
#endif

constexpr int kRows = 4;  // MR: rows of x per tile
constexpr int kCols = 4;  // NR: rows of W per tile

// Smallest share of a call worth handing to another thread, in multiply-adds.
// A call with less than two of these runs inline.
constexpr std::int64_t kMinChunkMacs = std::int64_t{1} << 13;

// Independent accumulator sets along k. A tile needs ~16 accumulator chains
// in flight to hide FMA latency; the full 4x4 tile has them, the narrower
// tail tiles (and the whole m = 1 decode step, which is all 1x4 tiles) get
// them by splitting k across 2 or 4 sets.
constexpr int accumulator_sets(int tiles) { return tiles >= 16 ? 1 : tiles >= 8 ? 2 : 4; }

// out[i, j] for i < MR, j < NR, where x points at row 0 of the tile's x rows,
// w at row 0 of its W rows, and out at element [0, 0]. k is the row length
// of x and w; n is the row length of out.
template <int MR, int NR>
void tile(const float* x, const float* w, float* out, std::int64_t k, std::int64_t n) {
  constexpr int KU = accumulator_sets(MR * NR);
  Vec acc[KU][MR][NR];
  for (int u = 0; u < KU; ++u)
    for (int i = 0; i < MR; ++i)
      for (int j = 0; j < NR; ++j) acc[u][i][j] = vec_zero();

  std::int64_t p = 0;
  for (; p + 4 * KU <= k; p += 4 * KU) {
    for (int u = 0; u < KU; ++u) {
      Vec xv[MR];
      for (int i = 0; i < MR; ++i) xv[i] = vec_load(x + i * k + p + 4 * u);
      for (int j = 0; j < NR; ++j) {
        const Vec wv = vec_load(w + j * k + p + 4 * u);
        for (int i = 0; i < MR; ++i) acc[u][i][j] = vec_fma(acc[u][i][j], xv[i], wv);
      }
    }
  }
  // Fewer than 4 * KU left: whole vectors into set 0, then scalars.
  for (; p + 4 <= k; p += 4) {
    Vec xv[MR];
    for (int i = 0; i < MR; ++i) xv[i] = vec_load(x + i * k + p);
    for (int j = 0; j < NR; ++j) {
      const Vec wv = vec_load(w + j * k + p);
      for (int i = 0; i < MR; ++i) acc[0][i][j] = vec_fma(acc[0][i][j], xv[i], wv);
    }
  }

  for (int u = 1; u < KU; ++u)
    for (int i = 0; i < MR; ++i)
      for (int j = 0; j < NR; ++j) acc[0][i][j] = vec_add(acc[0][i][j], acc[u][i][j]);

  for (int i = 0; i < MR; ++i) {
    for (int j = 0; j < NR; ++j) {
      float s = vec_sum(acc[0][i][j]);
      for (std::int64_t q = p; q < k; ++q) s += x[i * k + q] * w[j * k + q];
      out[i * n + j] = s;
    }
  }
}

// One NR-row panel of W against every row of x, kRows rows at a time. The
// last m % kRows rows get a tile of exactly that height.
template <int NR>
void panel(const float* x, const float* w, float* out, std::int64_t m, std::int64_t k,
           std::int64_t n) {
  std::int64_t i = 0;
  for (; i + kRows <= m; i += kRows) tile<kRows, NR>(x + i * k, w, out + i * n, k, n);

  static_assert(kRows == 4, "the row tail below handles exactly kRows - 1 leftover heights");
  x += i * k;
  out += i * n;
  switch (m - i) {
    case 3: tile<3, NR>(x, w, out, k, n); break;
    case 2: tile<2, NR>(x, w, out, k, n); break;
    case 1: tile<1, NR>(x, w, out, k, n); break;
    default: break;
  }
}

// ---------------------------------------------------------------------------
// Q8_0 weights
// ---------------------------------------------------------------------------
//
// ops.h defines a Q8_0 w as the F32 matrix of its q * d values. Both paths
// below compute with exactly those values, so they differ from ref::matmul
// only by reassociation, like the F32 kernel.
//
// Prefill (m >= kFusedMaxRows, or any m off AArch64) dequantizes one NR-row
// panel of W at a time into a per-thread fp32 scratch panel (NR * k floats,
// 9-25 KB here, so it stays in L1) and runs panel<NR> on it. The conversion
// is paid once per panel and spread over all m rows, and the arithmetic is
// then bit for bit the F32 kernel's on convert_to_f32(w).
//
// Decode (m < kFusedMaxRows on AArch64) has one row of x to spread the
// conversion over, so a scratch panel would only add a store and a reload.
// The fused kernel instead widens each block's 32 int8 to fp32 in registers,
// multiplies them against x, and applies the block's scale once to the
// block's partial sum. On an M4 P-core it converts about 20 G weights/s, so
// one thread is compute-bound below memory speed, and decode gains from
// Q8_0's 3.76x fewer bytes once several threads share the matrix.

/// f16 -> f32 for a block scale. tensor.h's f16_to_f32 is exact for every
/// input but branches on the exponent; every normal f16 instead converts by
/// moving its fields into place and rebiasing the exponent (+112), which is
/// all a quantizer's scales ever are, apart from all-zero or tiny blocks.
inline float scale_of(std::uint16_t h) {
  const std::uint32_t exp = h & 0x7c00u;
  if (exp == 0 || exp == 0x7c00u) return f16_to_f32(h);
  const std::uint32_t bits = (static_cast<std::uint32_t>(h & 0x8000u) << 16) |
                             ((static_cast<std::uint32_t>(h & 0x7fffu) << 13) + 0x38000000u);
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

#if defined(__aarch64__)
/// Rows below which the fused kernel beats dequantizing a panel. Measured
/// with minillm_bench --prompt-tokens m on the op.prefill.matmul_q8_0 rows,
/// one thread: at m = 2 the panel kernel already wins (q_proj 28.8 us
/// against 35.5 us fused), at m = 3 they tie, and at m = 4 the panel kernel
/// takes 0.6x the fused time. Dequantizing a panel costs about what one
/// fused row does, so it pays off from the second row that reuses it.
constexpr std::int64_t kFusedMaxRows = 2;

/// TBL indices that move byte i of a 16-byte vector into the top byte of
/// 32-bit lane i % 4 (index 255 is out of range and reads as 0), for the four
/// groups of four bytes.
alignas(16) constexpr std::uint8_t kSpread[4][16] = {
    {255, 255, 255, 0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3},
    {255, 255, 255, 4, 255, 255, 255, 5, 255, 255, 255, 6, 255, 255, 255, 7},
    {255, 255, 255, 8, 255, 255, 255, 9, 255, 255, 255, 10, 255, 255, 255, 11},
    {255, 255, 255, 12, 255, 255, 255, 13, 255, 255, 255, 14, 255, 255, 255, 15}};

/// sum_j q[j] * x[j] over one block, unscaled, as 4 lanes. xv holds the
/// block's 32 activations and spread the kSpread vectors.
///
/// Each q reaches fp32 in two instructions: a TBL puts it in the top byte of
/// a 32-bit lane, which as an int32 is q * 2^24 with the right sign, and a
/// fixed-point convert with 24 fraction bits turns that into q exactly. Sign
/// extending through int16 and int32 instead takes 2.5 instructions per four
/// weights; this is 13% faster per core, and bit for bit the same.
inline float32x4_t block_dot(const std::int8_t* qs, const float32x4_t* xv,
                             const uint8x16_t* spread) {
  const uint8x16_t q[2] = {vreinterpretq_u8_s8(vld1q_s8(qs)),
                           vreinterpretq_u8_s8(vld1q_s8(qs + 16))};
  float32x4_t f[8];
  for (int h = 0; h < 2; ++h) {
    for (int i = 0; i < 4; ++i) {
      f[4 * h + i] = vcvtq_n_f32_s32(vreinterpretq_s32_u8(vqtbl1q_u8(q[h], spread[i])), 24);
    }
  }
  // Two chains, so the eight multiply-adds are not one dependency chain.
  float32x4_t a = vmulq_f32(f[0], xv[0]);
  float32x4_t b = vmulq_f32(f[1], xv[1]);
  for (int i = 1; i < 4; ++i) {
    a = vfmaq_f32(a, f[2 * i], xv[2 * i]);
    b = vfmaq_f32(b, f[2 * i + 1], xv[2 * i + 1]);
  }
  return vaddq_f32(a, b);
}

/// out[r] = x · w[r] for r < NR: one row of x against NR consecutive Q8_0
/// rows with nb blocks each.
template <int NR>
void fused_rows(const float* x, const BlockQ8_0* w, float* out, std::int64_t nb) {
  uint8x16_t spread[4];
  for (int i = 0; i < 4; ++i) spread[i] = vld1q_u8(kSpread[i]);
  float32x4_t acc[NR];
  for (int r = 0; r < NR; ++r) acc[r] = vdupq_n_f32(0.0f);
  for (std::int64_t b = 0; b < nb; ++b) {
    float32x4_t xv[8];
    for (int i = 0; i < 8; ++i) xv[i] = vld1q_f32(x + b * kQ8_0Block + 4 * i);
    for (int r = 0; r < NR; ++r) {
      const BlockQ8_0& blk = w[r * nb + b];
      acc[r] = vfmaq_n_f32(acc[r], block_dot(blk.qs, xv, spread), scale_of(blk.d));
    }
  }
  for (int r = 0; r < NR; ++r) out[r] = vaddvq_f32(acc[r]);
}
#endif

/// `rows` consecutive rows of a Q8_0 matrix with nb blocks per row, as fp32
/// rows of nb * 32 floats at dst. Each element is q * d, which is exact.
void dequantize_rows(const BlockQ8_0* w, std::int64_t nb, std::int64_t rows, float* dst) {
#if defined(__aarch64__)
  uint8x16_t spread[4];
  for (int i = 0; i < 4; ++i) spread[i] = vld1q_u8(kSpread[i]);
#endif
  for (std::int64_t i = 0; i < rows * nb; ++i) {
    const BlockQ8_0& blk = w[i];
    const float d = scale_of(blk.d);
    float* o = dst + i * kQ8_0Block;
#if defined(__aarch64__)
    // q exactly, as in block_dot, then times d.
    const uint8x16_t q[2] = {vreinterpretq_u8_s8(vld1q_s8(blk.qs)),
                             vreinterpretq_u8_s8(vld1q_s8(blk.qs + 16))};
    for (int h = 0; h < 2; ++h) {
      for (int j = 0; j < 4; ++j) {
        const int32x4_t top = vreinterpretq_s32_u8(vqtbl1q_u8(q[h], spread[j]));
        vst1q_f32(o + 16 * h + 4 * j, vmulq_n_f32(vcvtq_n_f32_s32(top, 24), d));
      }
    }
#else
    for (std::int64_t j = 0; j < kQ8_0Block; ++j) o[j] = static_cast<float>(blk.qs[j]) * d;
#endif
  }
}

/// The Q8_0 matmul. Threads split the output features exactly as for F32
/// below, so here too the result does not depend on the thread count.
void matmul_q8_0(const float* px, const BlockQ8_0* pw, float* po, std::int64_t m, std::int64_t k,
                 std::int64_t n) {
  const std::int64_t nb = k / kQ8_0Block;
  const auto run = [&](std::int64_t begin, std::int64_t end) {
    const std::int64_t j_end = std::min(end * kCols, n);
#if defined(__aarch64__)
    if (m < kFusedMaxRows) {
      for (std::int64_t i = 0; i < m; ++i) {
        const float* xi = px + i * k;
        float* oi = po + i * n;
        std::int64_t j = begin * kCols;
        for (; j + kCols <= j_end; j += kCols) fused_rows<kCols>(xi, pw + j * nb, oi + j, nb);
        for (; j < j_end; ++j) fused_rows<1>(xi, pw + j * nb, oi + j, nb);
      }
      return;
    }
#endif
    // One scratch panel per thread, reused across calls; it grows to the
    // largest NR * k seen and is never shrunk.
    thread_local std::vector<float> scratch;
    if (scratch.size() < static_cast<std::size_t>(kCols * k)) {
      scratch.resize(static_cast<std::size_t>(kCols * k));
    }
    float* panel_w = scratch.data();
    for (std::int64_t j = begin * kCols; j < j_end; j += kCols) {
      const std::int64_t rows = std::min<std::int64_t>(kCols, j_end - j);
      dequantize_rows(pw + j * nb, nb, rows, panel_w);
      if (rows == kCols) {
        panel<kCols>(px, panel_w, po + j, m, k, n);
      } else {
        for (std::int64_t r = 0; r < rows; ++r) panel<1>(px, panel_w + r * k, po + j + r, m, k, n);
      }
    }
  };
  const std::int64_t unit_macs = std::max<std::int64_t>(1, m * k * kCols);
  kernel_parallel_for((n + kCols - 1) / kCols, (kMinChunkMacs + unit_macs - 1) / unit_macs,
                      std::ref(run));
}

}  // namespace

void matmul(const Tensor& x, const Tensor& w, Tensor& out) {
  require_matrix("x", x);
  require_matrix("w", w, /*q8_0_ok=*/true);
  require_matrix("out", out);

  const std::int64_t m = x.shape()[0];
  const std::int64_t k = x.shape()[1];
  const std::int64_t n = w.shape()[0];

  require_dim("w", w, 1, k, "in_features must match x width");
  require_dim("out", out, 0, m, "rows of x");
  require_dim("out", out, 1, n, "out_features of w");

  if (w.dtype() == DType::Q8_0) {
    matmul_q8_0(x.f32(), w.data_as<BlockQ8_0>(), out.f32(), m, k, n);
    return;
  }

  const float* px = x.f32();
  const float* pw = w.f32();
  float* po = out.f32();

  // Threads split the output features into runs of whole panels: unit u is
  // columns [u * kCols, (u + 1) * kCols), the last unit holds the n % kCols
  // leftovers. Every column then goes through the same tile as on one
  // thread, so the result does not depend on the thread count.
  const auto run = [&](std::int64_t begin, std::int64_t end) {
    const std::int64_t j_end = std::min(end * kCols, n);
    std::int64_t j = begin * kCols;
    for (; j + kCols <= j_end; j += kCols) panel<kCols>(px, pw + j * k, po + j, m, k, n);
    // Leftover W rows one at a time; panel<1> still blocks over x's rows.
    for (; j < j_end; ++j) panel<1>(px, pw + j * k, po + j, m, k, n);
  };
  const std::int64_t unit_macs = std::max<std::int64_t>(1, m * k * kCols);
  kernel_parallel_for((n + kCols - 1) / kCols, (kMinChunkMacs + unit_macs - 1) / unit_macs,
                      std::ref(run));
}

}  // namespace minillm::ops
