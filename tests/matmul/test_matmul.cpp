// Workflow 04-matmul owns this file.
//
// ops::matmul is checked two ways: against ref::matmul on random inputs (cheap,
// any shape, including the tails a blocked kernel special-cases) and against
// the torch golden data (ground truth).
//
// The Q8_0 cases at the end hold a quantized w to the same standard: ops.h
// defines it as the F32 matrix convert_to_f32(w), so the reference is
// ref::matmul on that matrix, which is ref's own Q8_0 branch to the bit.

#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/thread_invariant.h"
#include "minillm/loader.h"
#include "minillm/ops.h"

using namespace minillm;
using namespace minillm::test;

namespace {

std::string shape_label(std::int64_t m, std::int64_t k, std::int64_t n) {
  return "m=" + std::to_string(m) + " k=" + std::to_string(k) + " n=" + std::to_string(n);
}

Tensor nan_filled(const Shape& shape) {
  Tensor t = Tensor::empty(shape);
  std::fill_n(t.f32(), t.numel(), std::numeric_limits<float>::quiet_NaN());
  return t;
}

}  // namespace

TEST_CASE("ops::matmul agrees with ref::matmul at the model's shapes") {
  // [m, k] x [n, k] for every linear layer in the forward pass, at m = 1 (the
  // decode step) and m = 8 (a short prefill). o_proj has q_proj's shape and
  // gate_proj has up_proj's, so each distinct shape appears once. lm_head uses
  // the full 49152-row vocabulary; only the golden file trims it.
  struct Case {
    const char* name;
    std::int64_t k;
    std::int64_t n;
  };
  const Case cases[] = {
      {"q_proj/o_proj", 576, 576},     {"k_proj/v_proj", 576, 192},
      {"gate_proj/up_proj", 576, 1536}, {"down_proj", 1536, 576},
      {"lm_head", 576, 49152},
  };

  for (const std::int64_t m : {1, 8}) {
    for (const Case& c : cases) {
      const Tensor x = random_tensor({m, c.k}, 201);
      const Tensor w = random_tensor({c.n, c.k}, 202);
      Tensor expected = Tensor::zeros({m, c.n});
      Tensor actual = Tensor::zeros({m, c.n});

      ref::matmul(x, w, expected);
      ops::matmul(x, w, actual);
      assert_allclose(actual, expected, tol::kMatmul,
                      std::string("ops::matmul vs ref ") + c.name + " " +
                          shape_label(m, c.k, c.n));
    }
  }
}

TEST_CASE("ops::matmul is bitwise identical at every thread count") {
  // Threads split the output features into whole column panels, so every
  // element keeps its single-thread accumulation order: not close, equal.
  struct Case {
    const char* name;
    std::int64_t m;
    std::int64_t k;
    std::int64_t n;
  };
  const Case cases[] = {
      {"prefill q_proj/o_proj", 128, 576, 576},
      {"prefill k_proj/v_proj", 128, 576, 192},
      {"prefill gate_proj/up_proj", 128, 576, 1536},
      {"prefill down_proj", 128, 1536, 576},
      {"decode q_proj/o_proj", 1, 576, 576},
      {"decode k_proj/v_proj", 1, 576, 192},
      {"decode gate_proj/up_proj", 1, 576, 1536},
      {"decode down_proj", 1, 1536, 576},
      {"lm_head", 1, 576, 49152},
      {"n = 1", 5, 37, 1},
      {"n = 7", 128, 576, 7},
      {"n = 49152, a row tail", 3, 64, 49152},
      {"a leftover column in a threaded split", 7, 33, 1537},
  };
  for (const Case& c : cases) {
    const std::string label =
        std::string("ops::matmul ") + c.name + " " + shape_label(c.m, c.k, c.n);
    const Tensor x = random_tensor({c.m, c.k}, 211);
    const Tensor w = random_tensor({c.n, c.k}, 212);
    const Tensor single = check_thread_invariant(label, [&] {
      Tensor out = nan_filled({c.m, c.n});
      ops::matmul(x, w, out);
      return out;
    });
    Tensor expected = Tensor::zeros({c.m, c.n});
    ref::matmul(x, w, expected);
    assert_allclose(single, expected, tol::kMatmul, label + " vs ref");
  }
}

TEST_CASE("ops::matmul handles awkward sizes") {
  // Sizes that are not multiples of any plausible vector width or tile, which
  // is where a hand-written kernel's tail handling goes wrong.
  const std::int64_t sizes[] = {1, 2, 3, 5, 7, 9, 15, 17, 31, 33};
  for (const std::int64_t k : sizes) {
    for (const std::int64_t n : sizes) {
      const Tensor x = random_tensor({3, k}, 203);
      const Tensor w = random_tensor({n, k}, 204);
      Tensor expected = Tensor::zeros({3, n});
      Tensor actual = Tensor::zeros({3, n});
      ref::matmul(x, w, expected);
      ops::matmul(x, w, actual);
      assert_allclose(actual, expected, tol::kMatmul,
                      "ops::matmul vs ref k=" + std::to_string(k) + " n=" + std::to_string(n));
    }
  }
}

TEST_CASE("ops::matmul handles every row count") {
  // The sweep above fixes m = 3. A kernel that blocks rows has a row tail of
  // its own, so walk m past every plausible row block, at a k with both a
  // vector body and a remainder and an n that leaves a column tail as well.
  struct Inner {
    std::int64_t k;
    std::int64_t n;
  };
  const Inner inners[] = {{37, 19}, {576, 64}};
  std::vector<std::int64_t> rows;
  for (std::int64_t m = 1; m <= 17; ++m) rows.push_back(m);
  for (const std::int64_t m : {31, 33, 64}) rows.push_back(m);

  for (const Inner& in : inners) {
    for (const std::int64_t m : rows) {
      const Tensor x = random_tensor({m, in.k}, 205);
      const Tensor w = random_tensor({in.n, in.k}, 206);
      Tensor expected = Tensor::zeros({m, in.n});
      Tensor actual = Tensor::zeros({m, in.n});
      ref::matmul(x, w, expected);
      ops::matmul(x, w, actual);
      assert_allclose(actual, expected, tol::kMatmul,
                      "ops::matmul vs ref " + shape_label(m, in.k, in.n));
    }
  }
}

TEST_CASE("ops::matmul overwrites every output element") {
  // out is fully overwritten, never accumulated into. Starting from NaN means
  // an element that is skipped, or added to instead of stored, cannot pass.
  // k = 0 is an empty sum, which is 0.
  struct Case {
    std::int64_t m;
    std::int64_t k;
    std::int64_t n;
  };
  const Case cases[] = {{1, 576, 576}, {8, 1536, 576}, {5, 9, 7}, {3, 0, 4}};

  for (const Case& c : cases) {
    const Tensor x = random_tensor({c.m, c.k}, 207);
    const Tensor w = random_tensor({c.n, c.k}, 208);
    Tensor expected = Tensor::zeros({c.m, c.n});
    Tensor actual = Tensor::empty({c.m, c.n});
    std::fill_n(actual.f32(), actual.numel(), std::numeric_limits<float>::quiet_NaN());

    ref::matmul(x, w, expected);
    ops::matmul(x, w, actual);
    assert_allclose(actual, expected, tol::kMatmul,
                    "ops::matmul over NaN " + shape_label(c.m, c.k, c.n));
  }
}

TEST_CASE("ops::matmul rejects invalid arguments") {
  const Tensor x = Tensor::zeros({2, 3});
  Tensor out = Tensor::zeros({2, 4});

  // The cases ref::matmul is held to (tests/ops_ref/test_matmul.cpp).
  // w's second dimension is in_features and must match x's width.
  CHECK_THROWS_AS(ops::matmul(x, Tensor::zeros({4, 5}), out), std::invalid_argument);
  // out must be [m, n].
  CHECK_THROWS_AS(ops::matmul(x, Tensor::zeros({5, 3}), out), std::invalid_argument);
  // rank 3 is not a matrix.
  CHECK_THROWS_AS(ops::matmul(Tensor::zeros({2, 2, 2}), Tensor::zeros({2, 2}), out),
                  std::invalid_argument);

  // out has the wrong number of rows.
  Tensor out_rows = Tensor::zeros({3, 4});
  CHECK_THROWS_AS(ops::matmul(x, Tensor::zeros({4, 3}), out_rows), std::invalid_argument);

  // Every operand must be f32.
  Tensor out_bf16 = Tensor::zeros({2, 4}, DType::BF16);
  CHECK_THROWS_AS(ops::matmul(Tensor::zeros({2, 3}, DType::BF16), Tensor::zeros({4, 3}), out),
                  std::invalid_argument);
  CHECK_THROWS_AS(ops::matmul(x, Tensor::zeros({4, 3}, DType::BF16), out), std::invalid_argument);
  CHECK_THROWS_AS(ops::matmul(x, Tensor::zeros({4, 3}), out_bf16), std::invalid_argument);

  // Every operand must be contiguous: a column slice keeps its parent's row
  // stride, so it is not.
  Tensor out_view = Tensor::zeros({2, 8}).slice(1, 0, 4);
  CHECK_THROWS_AS(ops::matmul(Tensor::zeros({2, 6}).slice(1, 0, 3), Tensor::zeros({4, 3}), out),
                  std::invalid_argument);
  CHECK_THROWS_AS(ops::matmul(x, Tensor::zeros({4, 6}).slice(1, 0, 3), out),
                  std::invalid_argument);
  CHECK_THROWS_AS(ops::matmul(x, Tensor::zeros({4, 3}), out_view), std::invalid_argument);
}

TEST_CASE("ops::matmul matches torch") {
  for (const std::string variant : {"small", "qkv", "kv", "mlp_up", "mlp_down", "lm_head"}) {
    const std::string base = "ops/matmul_" + variant + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "x.npy", base + "w.npy", base + "out.npy"});

    const Tensor x = oracle_npy(base + "x.npy").to_tensor();
    const Tensor w = oracle_npy(base + "w.npy").to_tensor();
    const Tensor expected = oracle_npy(base + "out.npy").to_tensor();

    Tensor actual = Tensor::zeros(expected.shape());
    ops::matmul(x, w, actual);
    assert_allclose(actual, expected, tol::kMatmul, "ops::matmul " + variant);
  }
}

// ---------------------------------------------------------------------------
// Q8_0 weights
// ---------------------------------------------------------------------------

namespace {

/// A Q8_0 weight quantized from N(0, 0.05) values, about a real projection's
/// spread, plus its dequantized F32 matrix (what ops.h says it stands for).
struct QWeight {
  Tensor q;
  Tensor f32;
};

QWeight q8_0_weight(std::int64_t n, std::int64_t k, std::uint64_t seed) {
  Tensor w = random_tensor({n, k}, seed);
  for (std::int64_t i = 0; i < w.numel(); ++i) w.f32()[i] *= 0.05f;
  QWeight out;
  out.q = quantize_q8_0(w);
  out.f32 = convert_to_f32(out.q);
  return out;
}

/// Bitwise equality, for results that must match exactly.
void assert_identical(const Tensor& actual, const Tensor& expected, const std::string& label) {
  REQUIRE_MESSAGE(actual.shape() == expected.shape(),
                  label << ": shape " << actual.shape().to_string() << " vs "
                        << expected.shape().to_string());
  const float* a = actual.f32();
  const float* e = expected.f32();
  for (std::int64_t i = 0; i < actual.numel(); ++i) {
    if (std::memcmp(&a[i], &e[i], sizeof(float)) != 0) {
      FAIL_CHECK(label << ": first difference at index " << i << ": " << a[i] << " vs " << e[i]);
      return;
    }
  }
}

/// ops::matmul(x, w.q) against ref::matmul(x, w.f32), within kMatmul.
void check_q8_0_matmul(std::int64_t m, std::int64_t k, std::int64_t n, std::uint64_t seed,
                       const std::string& label) {
  const Tensor x = random_tensor({m, k}, seed);
  const QWeight w = q8_0_weight(n, k, seed + 1);
  Tensor expected = Tensor::zeros({m, n});
  Tensor actual = nan_filled({m, n});
  ref::matmul(x, w.f32, expected);
  ops::matmul(x, w.q, actual);
  assert_allclose(actual, expected, tol::kMatmul, label + " " + shape_label(m, k, n));
}

}  // namespace

TEST_CASE("ref::matmul with a Q8_0 w is ref::matmul on convert_to_f32(w), bit for bit") {
  for (const std::int64_t k : {32, 96}) {
    for (const std::int64_t n : {1, 5}) {
      const Tensor x = random_tensor({3, k}, 220);
      const QWeight w = q8_0_weight(n, k, 221);
      Tensor from_q8 = Tensor::zeros({3, n});
      Tensor from_f32 = Tensor::zeros({3, n});
      ref::matmul(x, w.q, from_q8);
      ref::matmul(x, w.f32, from_f32);
      assert_identical(from_q8, from_f32, "ref::matmul q8_0 " + shape_label(3, k, n));
    }
  }
}

TEST_CASE("ops::matmul with a Q8_0 w agrees with ref at the model's shapes") {
  // m = 1 is decode (the fused kernel on AArch64); 2, 3 and 8 are short
  // prefills (the dequantized-panel kernel).
  struct Case {
    const char* name;
    std::int64_t k;
    std::int64_t n;
  };
  const Case cases[] = {
      {"q_proj/o_proj", 576, 576},     {"k_proj/v_proj", 576, 192},
      {"gate_proj/up_proj", 576, 1536}, {"down_proj", 1536, 576},
      {"lm_head", 576, 49152},
  };
  for (const std::int64_t m : {1, 2, 3, 8}) {
    for (const Case& c : cases) {
      check_q8_0_matmul(m, c.k, c.n, 230, std::string("ops::matmul q8_0 vs ref ") + c.name);
    }
  }
}

TEST_CASE("ops::matmul with a Q8_0 w handles every row count and column tail") {
  // k is whole blocks by construction; n leaves column tails and m walks
  // past every row tile, on both sides of the fused/panel switch.
  const std::int64_t ks[] = {32, 64, 96, 160, 544};
  const std::int64_t ns[] = {1, 2, 3, 5, 7, 9, 17, 33};
  for (const std::int64_t k : ks) {
    for (const std::int64_t n : ns) {
      for (const std::int64_t m : {1, 2, 3, 5}) {
        check_q8_0_matmul(m, k, n, 240, "ops::matmul q8_0 awkward");
      }
    }
  }
  std::vector<std::int64_t> rows;
  for (std::int64_t m = 1; m <= 17; ++m) rows.push_back(m);
  for (const std::int64_t m : {31, 33, 64}) rows.push_back(m);
  for (const std::int64_t m : rows) {
    check_q8_0_matmul(m, 96, 19, 250, "ops::matmul q8_0 rows");
    check_q8_0_matmul(m, 576, 64, 251, "ops::matmul q8_0 rows");
  }
}

TEST_CASE("ops::matmul with a Q8_0 w is bitwise identical at every thread count") {
  struct Case {
    const char* name;
    std::int64_t m;
    std::int64_t k;
    std::int64_t n;
  };
  const Case cases[] = {
      {"decode gate_proj/up_proj", 1, 576, 1536},
      {"decode down_proj", 1, 1536, 576},
      {"decode lm_head", 1, 576, 49152},
      {"prefill q_proj/o_proj", 128, 576, 576},
      {"prefill down_proj", 64, 1536, 576},
      {"a leftover column in a threaded split", 7, 64, 1537},
      {"a leftover column, decode", 1, 64, 1537},
  };
  for (const Case& c : cases) {
    const std::string label =
        std::string("ops::matmul q8_0 ") + c.name + " " + shape_label(c.m, c.k, c.n);
    const Tensor x = random_tensor({c.m, c.k}, 260);
    const QWeight w = q8_0_weight(c.n, c.k, 261);
    const Tensor single = check_thread_invariant(label, [&] {
      Tensor out = nan_filled({c.m, c.n});
      ops::matmul(x, w.q, out);
      return out;
    });
    Tensor expected = Tensor::zeros({c.m, c.n});
    ref::matmul(x, w.f32, expected);
    assert_allclose(single, expected, tol::kMatmul, label + " vs ref");
  }
}

TEST_CASE("ops::matmul with a Q8_0 w: from 2 rows up it is the F32 kernel on the dequantized w") {
  // The prefill path dequantizes each W panel exactly and runs the F32
  // register tile on it, so it must equal ops::matmul on convert_to_f32(w)
  // bit for bit. (Decode on AArch64 uses a fused kernel that applies each
  // block's scale to a partial sum instead, which only agrees within
  // kMatmul; it is covered above.)
  for (const std::int64_t m : {2, 5, 8, 33}) {
    for (const std::int64_t n : {7, 576}) {
      const Tensor x = random_tensor({m, 576}, 270);
      const QWeight w = q8_0_weight(n, 576, 271);
      Tensor from_q8 = nan_filled({m, n});
      Tensor from_f32 = nan_filled({m, n});
      ops::matmul(x, w.q, from_q8);
      ops::matmul(x, w.f32, from_f32);
      assert_identical(from_q8, from_f32, "ops::matmul q8_0 panel " + shape_label(m, 576, n));
    }
  }
}

TEST_CASE("ops::matmul with a Q8_0 w: zero, subnormal-scale and full-range blocks") {
  // Hand-made blocks a quantizer of N(0, s) data rarely produces: an all-zero
  // block, the smallest subnormal scale, and q = +-127 throughout.
  constexpr std::int64_t n = 6;
  constexpr std::int64_t k = 64;
  std::vector<BlockQ8_0> blocks(static_cast<std::size_t>(n * k / 32));
  const std::uint16_t scales[] = {0x0000u, 0x0001u, 0x03ffu, 0x3c00u, 0x2e66u, 0x7bffu};
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    blocks[b].d = scales[b % 6];
    for (int j = 0; j < 32; ++j) {
      blocks[b].qs[j] = static_cast<std::int8_t>(b % 3 == 0 ? (j % 2 ? 127 : -127)
                                                            : (static_cast<int>(b) * 37 + j * 11) % 255 - 127);
    }
  }
  const Tensor wq = Tensor::wrap(blocks.data(), {n, k}, DType::Q8_0);
  const Tensor wf = convert_to_f32(wq);
  for (const std::int64_t m : {1, 4}) {
    const Tensor x = random_tensor({m, k}, 280);
    Tensor expected = Tensor::zeros({m, n});
    Tensor actual = nan_filled({m, n});
    ref::matmul(x, wf, expected);
    ops::matmul(x, wq, actual);
    assert_allclose(actual, expected, tol::kMatmul, "ops::matmul q8_0 special blocks m=" +
                                                       std::to_string(m));
  }
  // k = 0 is a valid Q8_0 width (no blocks at all), and an empty sum.
  const Tensor empty_w = Tensor::zeros({3, 0}, DType::Q8_0);
  Tensor out = nan_filled({2, 3});
  ops::matmul(Tensor::zeros({2, 0}), empty_w, out);
  for (std::int64_t i = 0; i < out.numel(); ++i) CHECK(out.f32()[i] == 0.0f);
}

TEST_CASE("ops::matmul and ref::matmul reject Q8_0 anywhere but a rank-2 w") {
  const QWeight w = q8_0_weight(4, 64, 290);
  const Tensor x = Tensor::zeros({2, 64});
  Tensor out = Tensor::zeros({2, 4});
  const Tensor xq = quantize_q8_0(x);
  Tensor out_q = Tensor::zeros({2, 32}, DType::Q8_0);
  const Tensor w_rank1 = w.q.row(0);
  const Tensor w_rank3 = w.q.reshape({2, 2, 64});

  CHECK_NOTHROW(ops::matmul(x, w.q, out));
  CHECK_NOTHROW(ref::matmul(x, w.q, out));
  for (const auto& mm : {&ops::matmul, &ref::matmul}) {
    CHECK_THROWS_AS(mm(xq, w.f32, out), std::invalid_argument);       // x must be f32
    CHECK_THROWS_AS(mm(xq, w.q, out), std::invalid_argument);
    CHECK_THROWS_AS(mm(Tensor::zeros({2, 32}), quantize_q8_0(Tensor::zeros({4, 32})), out_q),
                    std::invalid_argument);                              // out must be f32
    CHECK_THROWS_AS(mm(x, w_rank3, out), std::invalid_argument);       // w must be rank 2
    Tensor out1 = Tensor::zeros({1, 4});
    CHECK_THROWS_AS(mm(Tensor::zeros({1, 64}), w_rank1, out1), std::invalid_argument);
    // in_features must match: x is 32 wide, w is 64.
    Tensor out_k = Tensor::zeros({2, 4});
    CHECK_THROWS_AS(mm(Tensor::zeros({2, 32}), w.q, out_k), std::invalid_argument);
    // out must be [m, n].
    Tensor out_n = Tensor::zeros({2, 5});
    CHECK_THROWS_AS(mm(x, w.q, out_n), std::invalid_argument);
  }
}
