// Tensor is complete as of Phase 0, so these are real tests, not placeholders.

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "minillm/tensor.h"

using namespace minillm;

TEST_CASE("dtype metadata") {
  CHECK(dtype_size(DType::F32) == 4);
  CHECK(dtype_size(DType::BF16) == 2);
  CHECK(dtype_size(DType::F16) == 2);
  CHECK_THROWS_AS(dtype_size(DType::Q8_0), std::invalid_argument);

  CHECK(std::string(dtype_name(DType::F32)) == "f32");
  CHECK(std::string(dtype_name(DType::BF16)) == "bf16");

  CHECK(dtype_from_string("F32") == DType::F32);
  CHECK(dtype_from_string("BF16") == DType::BF16);
  CHECK(dtype_from_string("F16") == DType::F16);
  CHECK_THROWS_AS(dtype_from_string("I64"), std::invalid_argument);
}

TEST_CASE("bf16 round trip is exact for values representable in bf16") {
  // bf16 keeps the top 16 bits of an f32: 1 sign, 8 exponent, 7 mantissa.
  // Values needing no more than 7 explicit mantissa bits survive a round trip
  // exactly, at any exponent. 1 + 2^-7 is the smallest step above 1.
  for (const float v : {0.0f, 1.0f, -1.0f, 2.0f, 0.5f, -0.25f, 256.0f, 1.0078125f,
                        std::ldexp(-1.5f, 100), std::ldexp(1.0078125f, -60)}) {
    CHECK(bf16_to_f32(f32_to_bf16(v)) == v);
  }
  // Rounding is to nearest even, so a value needing more mantissa lands close.
  const float x = 3.14159265f;
  CHECK(std::abs(bf16_to_f32(f32_to_bf16(x)) - x) < 0.02f);
  CHECK(bf16_to_f32(0x0000) == 0.0f);
}

TEST_CASE("f16 conversion covers normals, subnormals and specials") {
  CHECK(f16_to_f32(0x0000) == 0.0f);
  CHECK(f16_to_f32(0x3C00) == 1.0f);
  CHECK(f16_to_f32(0xBC00) == -1.0f);
  CHECK(f16_to_f32(0x4000) == 2.0f);
  CHECK(f16_to_f32(0x7C00) == std::numeric_limits<float>::infinity());
  CHECK(std::isnan(f16_to_f32(0x7E00)));
  // Smallest positive subnormal: 2^-24.
  CHECK(f16_to_f32(0x0001) == doctest::Approx(5.9604645e-8f));
  // Largest subnormal, just below 2^-14.
  CHECK(f16_to_f32(0x03FF) == doctest::Approx(6.0975552e-5f));
}

TEST_CASE("Shape basics") {
  const Shape s{2, 3, 4};
  CHECK(s.ndim() == 3);
  CHECK(s[0] == 2);
  CHECK(s[2] == 4);
  CHECK(s.numel() == 24);
  CHECK(s.to_string() == "[2, 3, 4]");
  CHECK_THROWS_AS(s[3], std::out_of_range);
  CHECK_THROWS_AS(s[-1], std::out_of_range);

  CHECK(s == Shape{2, 3, 4});
  CHECK(s != Shape{2, 3});
  CHECK(s != Shape{2, 4, 3});

  // Rank 0 means "no shape", not "scalar".
  const Shape empty;
  CHECK(empty.ndim() == 0);
  CHECK(empty.numel() == 0);

  CHECK_THROWS_AS((Shape{1, 2, 3, 4, 5}), std::invalid_argument);

  const std::int64_t dims[2] = {5, 6};
  const Shape from_ptr(dims, 2);
  CHECK(from_ptr == Shape{5, 6});
}

TEST_CASE("default Tensor is empty") {
  const Tensor t;
  CHECK(t.is_empty());
  CHECK(t.ndim() == 0);
  CHECK(t.numel() == 0);
  CHECK(t.data() == nullptr);
  CHECK_FALSE(t.owns_data());
}

TEST_CASE("zeros and empty allocate owning storage") {
  Tensor t = Tensor::zeros({2, 3});
  CHECK(t.owns_data());
  CHECK_FALSE(t.is_empty());
  CHECK(t.numel() == 6);
  CHECK(t.dtype() == DType::F32);
  CHECK(t.is_contiguous());
  CHECK(t.stride(0) == 3);
  CHECK(t.stride(1) == 1);
  CHECK_THROWS_AS(t.stride(2), std::out_of_range);
  for (std::int64_t i = 0; i < t.numel(); ++i) CHECK(t.f32()[i] == 0.0f);

  Tensor u = Tensor::empty({4}, DType::BF16);
  CHECK(u.dtype() == DType::BF16);
  CHECK(u.numel() == 4);
  CHECK_THROWS_AS(u.f32(), std::invalid_argument);  // wrong dtype

  CHECK_THROWS_AS(Tensor::zeros({1, 2, 3}, DType::Q8_0), std::invalid_argument);
  CHECK_THROWS_AS(Tensor::zeros(Shape{}), std::invalid_argument);  // rank 0
}

TEST_CASE("wrap is a non-owning view") {
  std::vector<float> data{1, 2, 3, 4, 5, 6};
  Tensor t = Tensor::wrap(data.data(), {2, 3});
  CHECK_FALSE(t.owns_data());
  CHECK(t.f32() == data.data());
  t.f32()[0] = 42.0f;
  CHECK(data[0] == 42.0f);  // writes land in the caller's buffer
}

TEST_CASE("strides and offset address elements row-major") {
  Tensor t = Tensor::zeros({2, 3, 4});
  CHECK(t.stride(0) == 12);
  CHECK(t.stride(1) == 4);
  CHECK(t.stride(2) == 1);
  CHECK(t.offset(0, 0, 0) == 0);
  CHECK(t.offset(1, 0, 0) == 12);
  CHECK(t.offset(0, 2, 3) == 11);
  CHECK(t.offset(1, 2, 3) == 23);
}

TEST_CASE("reshape shares storage and requires a matching element count") {
  Tensor t = Tensor::zeros({2, 6});
  t.f32()[7] = 1.0f;

  Tensor r = t.reshape({3, 4});
  CHECK(r.shape() == Shape{3, 4});
  CHECK(r.f32() == t.f32());  // same storage
  CHECK(r.f32()[7] == 1.0f);
  CHECK(r.owns_data());  // the view keeps the buffer alive

  CHECK_THROWS_AS(t.reshape({5, 5}), std::invalid_argument);
}

TEST_CASE("slice along dimension 0 stays contiguous") {
  Tensor t = Tensor::zeros({4, 3});
  for (std::int64_t i = 0; i < 12; ++i) t.f32()[i] = static_cast<float>(i);

  Tensor s = t.slice(0, 1, 2);
  CHECK(s.shape() == Shape{2, 3});
  CHECK(s.is_contiguous());
  CHECK(s.f32()[0] == 3.0f);
  CHECK(s.f32()[5] == 8.0f);

  CHECK_THROWS_AS(t.slice(0, 3, 2), std::out_of_range);
  CHECK_THROWS_AS(t.slice(2, 0, 1), std::out_of_range);
  CHECK_THROWS_AS(t.slice(0, -1, 1), std::out_of_range);
}

TEST_CASE("slice along an inner dimension is non-contiguous") {
  Tensor t = Tensor::zeros({4, 3});
  for (std::int64_t i = 0; i < 12; ++i) t.f32()[i] = static_cast<float>(i);

  Tensor s = t.slice(1, 1, 2);
  CHECK(s.shape() == Shape{4, 2});
  CHECK_FALSE(s.is_contiguous());
  CHECK(s.f32()[s.offset(0, 0)] == 1.0f);
  CHECK(s.f32()[s.offset(1, 0)] == 4.0f);
  CHECK(s.f32()[s.offset(3, 1)] == 11.0f);

  // copy_contiguous is the way back to something the ops will accept.
  Tensor c = s.copy_contiguous();
  CHECK(c.is_contiguous());
  CHECK(c.shape() == s.shape());
  CHECK(c.f32()[0] == 1.0f);
  CHECK(c.f32()[1] == 2.0f);
  CHECK(c.f32()[2] == 4.0f);
  CHECK(c.f32()[7] == 11.0f);
}

TEST_CASE("row drops the leading dimension") {
  Tensor t = Tensor::zeros({3, 2, 4});
  for (std::int64_t i = 0; i < t.numel(); ++i) t.f32()[i] = static_cast<float>(i);

  Tensor r = t.row(1);
  CHECK(r.shape() == Shape{2, 4});
  CHECK(r.is_contiguous());
  CHECK(r.f32()[0] == 8.0f);
  CHECK(r.stride(0) == 4);
  CHECK(r.stride(1) == 1);

  // The KV-cache access pattern: row(layer) then slice(0, 0, length).
  Tensor prefix = t.row(2).slice(0, 0, 1);
  CHECK(prefix.shape() == Shape{1, 4});
  CHECK(prefix.f32()[0] == 16.0f);

  CHECK_THROWS_AS(t.row(3), std::out_of_range);
  CHECK_THROWS_AS(t.row(0).row(0).row(0), std::invalid_argument);  // rank too low
}

TEST_CASE("views keep the owning buffer alive") {
  Tensor view;
  {
    Tensor owner = Tensor::zeros({2, 2});
    owner.f32()[3] = 7.0f;
    view = owner.row(1);
  }  // owner is gone, but its storage is not
  CHECK(view.f32()[1] == 7.0f);
  CHECK(view.owns_data());
}

TEST_CASE("to_string describes the tensor") {
  CHECK(Tensor::zeros({2, 3}).to_string() == "f32[2, 3]");
  std::vector<float> data(6);
  CHECK(Tensor::wrap(data.data(), {2, 3}).to_string() == "f32[2, 3] (view)");
  CHECK(Tensor::zeros({4, 3}).slice(1, 0, 2).to_string() == "f32[4, 2] (strided 3, 1)");
}

// Every shape below is chosen so that the check under test is the only thing
// that can reject it: without the check, the unchecked int64 arithmetic wraps
// (or, under UBSan, aborts) and the call quietly succeeds.

namespace {
constexpr std::int64_t kTwoTo(int n) { return std::int64_t{1} << n; }
}  // namespace

TEST_CASE("Shape::numel throws instead of overflowing") {
  CHECK_THROWS_AS((Shape{kTwoTo(32), kTwoTo(32)}.numel()), std::overflow_error);  // wraps to 0
  CHECK_THROWS_AS((Shape{kTwoTo(62), 2}.numel()), std::overflow_error);           // 2^63
  CHECK(Shape{std::numeric_limits<std::int64_t>::max(), 1}.numel() ==
        std::numeric_limits<std::int64_t>::max());
  // A zero extent makes the count 0, wherever it sits: multiplying left to
  // right would overflow before reaching it.
  CHECK(Shape{kTwoTo(62), kTwoTo(62), 0}.numel() == 0);
  CHECK(Shape{0, kTwoTo(62), kTwoTo(62)}.numel() == 0);
}

TEST_CASE("the factories reject a shape whose element count overflows") {
  // 2^64 elements: an unchecked product wraps to 0, and zeros() would hand
  // back a zero-byte buffer claiming 2^64 elements.
  const Shape huge{kTwoTo(32), kTwoTo(32)};
  const doctest::Contains names_shape("[4294967296, 4294967296]");
  CHECK_THROWS_WITH_AS(Tensor::zeros(huge), names_shape, std::invalid_argument);
  CHECK_THROWS_WITH_AS(Tensor::empty(huge, DType::BF16), names_shape, std::invalid_argument);
  float x = 0.0f;
  CHECK_THROWS_WITH_AS(Tensor::wrap(&x, huge), names_shape, std::invalid_argument);
  // The same overflow in the outer dimensions of a rank-4 shape.
  CHECK_THROWS_AS(Tensor::zeros({kTwoTo(40), kTwoTo(40), 1, 1}), std::invalid_argument);
}

TEST_CASE("an empty shape is valid only if its strides fit") {
  // A zero extent empties the tensor, and zeroes every stride outside it.
  // These two are valid; Arena::tensor relies on the first.
  const Tensor a = Tensor::zeros({kTwoTo(62), 0, kTwoTo(62)});
  CHECK(a.numel() == 0);
  CHECK(a.stride(0) == 0);
  CHECK(a.stride(1) == kTwoTo(62));
  CHECK(a.is_contiguous());
  const Tensor b = Tensor::zeros({kTwoTo(62), kTwoTo(62), 0});
  CHECK(b.numel() == 0);
  CHECK(b.stride(0) == 0);
  // Here dimension 0 would need a stride of 2^124.
  const Shape unrepresentable{0, kTwoTo(62), kTwoTo(62)};
  CHECK_THROWS_WITH_AS(Tensor::zeros(unrepresentable), doctest::Contains("strides"),
                       std::invalid_argument);
  CHECK_THROWS_AS(Tensor::wrap(nullptr, unrepresentable), std::invalid_argument);
}

TEST_CASE("the factories reject a shape whose byte count overflows") {
  // 2^62 f32 elements count fine but take 2^64 bytes, which an unchecked
  // size_t product wraps to 0.
  CHECK_THROWS_WITH_AS(Tensor::zeros({kTwoTo(31), kTwoTo(31)}),
                       doctest::Contains("f32[2147483648, 2147483648]"), std::invalid_argument);
  // The limit is the largest byte count int64 (and ptrdiff_t) can hold, so
  // every byte offset into a tensor fits a signed integer too.
  float x = 0.0f;
  CHECK_THROWS_AS(Tensor::wrap(&x, {kTwoTo(61)}), std::invalid_argument);         // 2^63 bytes
  CHECK_THROWS_AS(Tensor::wrap(&x, {kTwoTo(62)}, DType::BF16), std::invalid_argument);
  CHECK_NOTHROW(Tensor::wrap(&x, {kTwoTo(61) - 1}));  // 2^63 - 4 bytes: no allocation, fits
  CHECK_NOTHROW(Tensor::wrap(&x, {kTwoTo(62) - 1}, DType::BF16));
}

TEST_CASE("reshape rejects a shape whose element count only matches after wrapping") {
  // 11 * 1676976733973595602 = 2^64 + 6, which an unchecked int64 product
  // wraps to exactly the 6 elements this tensor has.
  const Tensor t = Tensor::zeros({2, 3});
  CHECK_THROWS_WITH_AS(t.reshape({11, 1676976733973595602}), doctest::Contains("too large"),
                       std::invalid_argument);
  // 2^64 wraps to 0, the element count of an empty tensor.
  CHECK_THROWS_WITH_AS(Tensor::zeros({0}).reshape({kTwoTo(32), kTwoTo(32)}),
                       doctest::Contains("too large"), std::invalid_argument);
}

TEST_CASE("slice rejects a range whose end overflows") {
  const Tensor t = Tensor::zeros({4});
  constexpr std::int64_t kMax = std::numeric_limits<std::int64_t>::max();
  // start + count overflows; wrapped, it is negative and passes "<= 4".
  CHECK_THROWS_AS(t.slice(0, 1, kMax), std::out_of_range);
  CHECK_THROWS_AS(t.slice(0, kMax, 1), std::out_of_range);
  CHECK_THROWS_WITH_AS(t.slice(0, 2, kMax), doctest::Contains("from 2"), std::out_of_range);
  CHECK(t.slice(0, 4, 0).numel() == 0);  // an empty range at the very end is fine
}

TEST_CASE("slicing an empty tensor does not move its pointer") {
  // The buffer is zero bytes long, so any step past its start points outside
  // it. Here the step is 2 elements, past the end of nothing.
  const Tensor e = Tensor::zeros({0, 4});
  CHECK(e.slice(1, 2, 2).data() == e.data());
  // And here (2^61 - 1) * 2 elements of 4 bytes wraps a 64-bit address.
  const Tensor big = Tensor::zeros({0, kTwoTo(61), 2});
  CHECK(big.slice(1, kTwoTo(61) - 1, 1).data() == big.data());
}

// ---------------------------------------------------------------------------
// f32_to_f16 and Q8_0
// ---------------------------------------------------------------------------

namespace {

std::uint32_t bits_of(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

float float_of(std::uint32_t u) {
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool f16_is_nan(std::uint16_t h) { return (h & 0x7c00u) == 0x7c00u && (h & 0x03ffu) != 0; }

/// Bytes of a Q8_0 tensor with `blocks` blocks, each byte a distinct value,
/// 2-byte aligned as BlockQ8_0 requires.
std::vector<BlockQ8_0> numbered_blocks(std::int64_t blocks) {
  std::vector<BlockQ8_0> v(static_cast<std::size_t>(blocks));
  auto* bytes = reinterpret_cast<unsigned char*>(v.data());
  for (std::size_t i = 0; i < v.size() * sizeof(BlockQ8_0); ++i) {
    bytes[i] = static_cast<unsigned char>(i * 7 + 3);
  }
  return v;
}

}  // namespace

TEST_CASE("f32_to_f16 round-trips every f16 value") {
  for (std::uint32_t h = 0; h <= 0xffffu; ++h) {
    const auto h16 = static_cast<std::uint16_t>(h);
    if (f16_is_nan(h16)) {
      CHECK(f16_is_nan(f32_to_f16(f16_to_f32(h16))));
      continue;
    }
    if (f32_to_f16(f16_to_f32(h16)) != h16) {
      FAIL_CHECK("f16 0x" << std::hex << h << " does not round-trip");
    }
  }
}

TEST_CASE("f32_to_f16 rounds to nearest, ties to even, at every f16 boundary") {
  // Between each pair of adjacent non-negative f16 values a < b, the midpoint
  // (exact in f32: 12 significant bits) must go to whichever of a and b is
  // even, and the floats just below and above it to a and to b. Above 65504
  // the next value would be 65536, which is past the f16 range: inf.
  for (std::uint32_t a = 0; a < 0x7c00u; ++a) {
    const auto lo = static_cast<std::uint16_t>(a);
    const auto hi = static_cast<std::uint16_t>(a + 1);
    const float fa = f16_to_f32(lo);
    const float fb = a + 1 == 0x7c00u ? 65536.0f : f16_to_f32(hi);
    const float mid = (fa + fb) / 2;
    REQUIRE(mid > fa);
    REQUIRE(mid < fb);
    const std::uint16_t even = (lo & 1u) == 0 ? lo : hi;
    if (f32_to_f16(mid) != even || f32_to_f16(std::nextafter(mid, 0.0f)) != lo ||
        f32_to_f16(std::nextafter(mid, fb)) != hi || f32_to_f16(-mid) != (even | 0x8000u)) {
      FAIL_CHECK("wrong rounding between f16 0x" << std::hex << a << " and 0x" << a + 1);
    }
  }
}

TEST_CASE("f32_to_f16 is the nearest f16, by definition, across the float range") {
  // A sample of every 1021st positive float, from the smallest subnormal to
  // inf: the result's distance to x is no larger than either neighbour's,
  // and a tie picks the even one. Distances are taken in double, where they
  // are exact.
  for (std::uint64_t u = 1; u < 0x7f800000u; u += 1021) {
    const float x = float_of(static_cast<std::uint32_t>(u));
    const std::uint16_t h = f32_to_f16(x);
    if (h == 0x7c00u) {
      if (x < 65520.0f) FAIL_CHECK(x << " overflowed to inf");
      continue;
    }
    const double dx = x;
    const double dh = f16_to_f32(h);
    const double below = h == 0 ? -f16_to_f32(1) : f16_to_f32(static_cast<std::uint16_t>(h - 1));
    const double above = h == 0x7bffu ? 65536.0 : f16_to_f32(static_cast<std::uint16_t>(h + 1));
    const double err = std::fabs(dx - dh);
    const bool nearest = err <= std::fabs(dx - below) && err <= std::fabs(dx - above);
    const bool tie_even = (err != std::fabs(dx - below) && err != std::fabs(dx - above)) ||
                          (h & 1u) == 0;
    if (!nearest || !tie_even) FAIL_CHECK(x << " -> f16 0x" << std::hex << h);
  }
}

TEST_CASE("f32_to_f16 special values") {
  CHECK(f32_to_f16(0.0f) == 0x0000u);
  CHECK(f32_to_f16(-0.0f) == 0x8000u);
  CHECK(f32_to_f16(1.0f) == 0x3c00u);
  CHECK(f32_to_f16(-2.0f) == 0xc000u);
  CHECK(f32_to_f16(65504.0f) == 0x7bffu);
  CHECK(f32_to_f16(1e10f) == 0x7c00u);
  CHECK(f32_to_f16(-1e10f) == 0xfc00u);
  CHECK(f32_to_f16(std::numeric_limits<float>::infinity()) == 0x7c00u);
  CHECK(f32_to_f16(std::numeric_limits<float>::max()) == 0x7c00u);
  CHECK(f16_is_nan(f32_to_f16(std::numeric_limits<float>::quiet_NaN())));
  CHECK(f16_is_nan(f32_to_f16(float_of(0x7f800001u))));  // signalling NaN stays a NaN
  CHECK(f32_to_f16(std::numeric_limits<float>::denorm_min()) == 0x0000u);
  CHECK(f32_to_f16(0x1p-24f) == 0x0001u);  // the smallest f16 subnormal
  CHECK(f32_to_f16(0x1p-14f) == 0x0400u);  // the smallest f16 normal
  CHECK(f32_to_f16(0x1.ff8p-15f) == 0x03ffu);  // the largest f16 subnormal
  CHECK(f32_to_f16(0x1.ffcp-15f) == 0x0400u);  // halfway to the next: ties to even
  CHECK(bits_of(f16_to_f32(f32_to_f16(0.1f))) == bits_of(0.0999755859375f));
}

TEST_CASE("dtype_nbytes counts whole Q8_0 blocks and rejects partial or overflowing ones") {
  CHECK(sizeof(BlockQ8_0) == 34);
  CHECK(dtype_nbytes(DType::F32, 3) == 12);
  CHECK(dtype_nbytes(DType::BF16, 3) == 6);
  CHECK(dtype_nbytes(DType::Q8_0, 0) == 0);
  CHECK(dtype_nbytes(DType::Q8_0, 32) == 34);
  CHECK(dtype_nbytes(DType::Q8_0, 576 * 1536) == 576 * 1536 / 32 * 34);
  CHECK_THROWS_WITH_AS(dtype_nbytes(DType::Q8_0, 33), doctest::Contains("whole number"),
                       std::invalid_argument);
  CHECK_THROWS_AS(dtype_nbytes(DType::Q8_0, -32), std::invalid_argument);
  CHECK_THROWS_AS(dtype_nbytes(DType::F32, -1), std::invalid_argument);
  CHECK_THROWS_WITH_AS(dtype_nbytes(DType::F32, kTwoTo(62)), doctest::Contains("overflow"),
                       std::invalid_argument);
  // 34/32 bytes per element: 2^63 - 32 elements are 2^58 - 1 blocks, whose
  // bytes overflow int64 although the element count does not.
  CHECK_THROWS_WITH_AS(dtype_nbytes(DType::Q8_0, std::numeric_limits<std::int64_t>::max() / 32 * 32),
                       doctest::Contains("overflow"), std::invalid_argument);
  CHECK_THROWS_AS(dtype_size(DType::Q8_0), std::invalid_argument);
  CHECK(std::string(dtype_name(DType::Q8_0)) == "q8_0");
}

TEST_CASE("Q8_0 tensors: the last dimension is whole blocks, and nbytes counts them") {
  const Tensor t = Tensor::zeros({2, 64}, DType::Q8_0);
  CHECK(t.dtype() == DType::Q8_0);
  CHECK(t.numel() == 128);
  CHECK(t.nbytes() == 4 * 34);
  CHECK(t.stride(0) == 64);  // strides stay in elements
  CHECK(t.stride(1) == 1);
  CHECK(t.is_contiguous());
  CHECK(t.to_string() == "q8_0[2, 64]");
  CHECK_THROWS_AS(t.f32(), std::invalid_argument);
  const auto* bytes = static_cast<const unsigned char*>(t.data());
  for (std::size_t i = 0; i < t.nbytes(); ++i) CHECK(bytes[i] == 0);

  CHECK(Tensor::empty({32}, DType::Q8_0).nbytes() == 34);
  CHECK(Tensor::zeros({3, 0}, DType::Q8_0).nbytes() == 0);  // 0 is a multiple of 32
  CHECK(Tensor::zeros({2, 3}).nbytes() == 24);
  CHECK(Tensor().nbytes() == 0);

  CHECK_THROWS_WITH_AS(Tensor::zeros({2, 48}, DType::Q8_0), doctest::Contains("multiple of 32"),
                       std::invalid_argument);
  CHECK_THROWS_AS(Tensor::empty({64, 1}, DType::Q8_0), std::invalid_argument);
  std::vector<BlockQ8_0> blocks = numbered_blocks(4);
  CHECK_THROWS_AS(Tensor::wrap(blocks.data(), {2, 16}, DType::Q8_0), std::invalid_argument);
  // 31 * 2^58 elements fit int64, but their 34-byte blocks do not.
  CHECK_THROWS_WITH_AS(Tensor::wrap(blocks.data(), {31, kTwoTo(58)}, DType::Q8_0),
                       doctest::Contains("blocks"), std::invalid_argument);
}

TEST_CASE("Q8_0 wrap needs 2-byte aligned data") {
  std::vector<BlockQ8_0> blocks = numbered_blocks(3);
  auto* base = reinterpret_cast<std::byte*>(blocks.data());
  CHECK_NOTHROW(Tensor::wrap(base, {2, 32}, DType::Q8_0));
  CHECK_NOTHROW(Tensor::wrap(base + 2, {2, 32}, DType::Q8_0));
  CHECK_THROWS_WITH_AS(Tensor::wrap(base + 1, {2, 32}, DType::Q8_0), doctest::Contains("aligned"),
                       std::invalid_argument);
  // Other dtypes have never required alignment.
  CHECK_NOTHROW(Tensor::wrap(base + 1, {2}, DType::BF16));
}

TEST_CASE("Q8_0 row and slice address whole blocks") {
  std::vector<BlockQ8_0> blocks = numbered_blocks(12);
  const auto* base = reinterpret_cast<const std::byte*>(blocks.data());
  const Tensor t = Tensor::wrap(blocks.data(), {4, 96}, DType::Q8_0);  // 3 blocks per row

  const Tensor r2 = t.row(2);
  CHECK(r2.shape() == Shape{96});
  CHECK(r2.dtype() == DType::Q8_0);
  CHECK(r2.data() == base + 2 * 3 * 34);

  const Tensor s = t.slice(0, 1, 2);
  CHECK(s.shape() == Shape{2, 96});
  CHECK(s.is_contiguous());
  CHECK(s.data() == base + 1 * 3 * 34);
  CHECK(s.row(1).data() == base + 2 * 3 * 34);

  // The last dimension holds the blocks; no view may split one.
  CHECK_THROWS_WITH_AS(t.slice(1, 0, 32), doctest::Contains("last dimension"),
                       std::invalid_argument);
  CHECK_THROWS_AS(r2.slice(0, 32, 32), std::invalid_argument);
  CHECK_THROWS_AS(t.slice(0, 3, 2), std::out_of_range);  // bounds are checked first, as before
}

TEST_CASE("Q8_0 reshape keeps rows on blocks") {
  const Tensor t = Tensor::zeros({4, 64}, DType::Q8_0);
  CHECK(t.reshape({8, 32}).shape() == Shape{8, 32});
  CHECK(t.reshape({256}).nbytes() == t.nbytes());
  CHECK(t.reshape({2, 2, 64}).data() == t.data());
  CHECK_THROWS_WITH_AS(t.reshape({16, 16}), doctest::Contains("multiple of 32"),
                       std::invalid_argument);
  CHECK_THROWS_AS(t.reshape({4, 32}), std::invalid_argument);  // element count changes
}

TEST_CASE("Q8_0 copy_contiguous copies the blocks of a strided view") {
  // [2, 3, 64]: two blocks per innermost row, six rows in all. Slicing the
  // middle dimension leaves rows {1, 2} and {4, 5}, which are not adjacent.
  std::vector<BlockQ8_0> blocks = numbered_blocks(12);
  const Tensor t = Tensor::wrap(blocks.data(), {2, 3, 64}, DType::Q8_0);
  const Tensor view = t.slice(1, 1, 2);
  CHECK_FALSE(view.is_contiguous());

  const Tensor c = view.copy_contiguous();
  CHECK(c.shape() == Shape{2, 2, 64});
  CHECK(c.is_contiguous());
  CHECK(c.owns_data());
  REQUIRE(c.nbytes() == 8 * sizeof(BlockQ8_0));
  const auto* got = static_cast<const BlockQ8_0*>(c.data());
  const int rows[] = {1, 2, 4, 5};
  for (int r = 0; r < 4; ++r) {
    for (int b = 0; b < 2; ++b) {
      CHECK(std::memcmp(&got[r * 2 + b], &blocks[static_cast<std::size_t>(rows[r] * 2 + b)],
                        sizeof(BlockQ8_0)) == 0);
    }
  }
  // A contiguous source copies byte for byte.
  const Tensor whole = t.copy_contiguous();
  CHECK(std::memcmp(whole.data(), blocks.data(), whole.nbytes()) == 0);
}
