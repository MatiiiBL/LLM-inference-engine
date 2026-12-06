// Workflow 06-attention-kv owns this file.
//
// KVCache is implemented in Phase 0, so these are real tests. They pin the
// layout ([layer][position][kv_head][head_dim], separate K and V) and the
// "store does not advance seq_len" contract — both things an optimization
// pass is likely to want to change, and both things the model relies on.
// The opt-in BF16 storage keeps the layout and rounds in store().

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common/random.h"
#include "minillm/kv_cache.h"

using namespace minillm;
using namespace minillm::test;

TEST_CASE("KVCache reports its geometry and allocates both buffers") {
  KVCache cache(4, 32, 3, 64);
  CHECK(cache.n_layers() == 4);
  CHECK(cache.max_seq_len() == 32);
  CHECK(cache.n_kv_heads() == 3);
  CHECK(cache.head_dim() == 64);
  CHECK(cache.seq_len() == 0);
  // Two buffers of 4 * 32 * 3 * 64 floats.
  CHECK(cache.bytes() == 2u * 4 * 32 * 3 * 64 * sizeof(float));

  CHECK_THROWS_AS(KVCache(0, 32, 3, 64), std::invalid_argument);
  CHECK_THROWS_AS(KVCache(4, 0, 3, 64), std::invalid_argument);
  CHECK_THROWS_AS(KVCache(4, 32, 0, 64), std::invalid_argument);
  CHECK_THROWS_AS(KVCache(4, 32, 3, 0), std::invalid_argument);
}

TEST_CASE("KVCache::for_model takes its sizes from the config") {
  ModelConfig cfg;
  cfg.num_hidden_layers = 30;
  cfg.num_key_value_heads = 3;
  cfg.head_dim = 64;
  cfg.max_position_embeddings = 8192;

  const KVCache cache = KVCache::for_model(cfg, 128);
  CHECK(cache.n_layers() == 30);
  CHECK(cache.max_seq_len() == 128);
  CHECK(cache.n_kv_heads() == 3);
  CHECK(cache.head_dim() == 64);

  CHECK_THROWS_AS(KVCache::for_model(cfg, 0), std::invalid_argument);
  CHECK_THROWS_AS(KVCache::for_model(cfg, 8193), std::invalid_argument);
}

TEST_CASE("KVCache stores keys and values separately, per layer and position") {
  const std::int64_t n_kv_heads = 2;
  const std::int64_t head_dim = 3;
  const std::int64_t slot = n_kv_heads * head_dim;
  KVCache cache(2, 4, n_kv_heads, head_dim);

  std::vector<float> k(static_cast<std::size_t>(slot));
  std::vector<float> v(static_cast<std::size_t>(slot));
  for (std::int64_t i = 0; i < slot; ++i) {
    k[static_cast<std::size_t>(i)] = static_cast<float>(100 + i);
    v[static_cast<std::size_t>(i)] = static_cast<float>(200 + i);
  }
  cache.store(1, 2, k.data(), v.data());
  cache.set_seq_len(3);

  const Tensor k_view = cache.k(1, 3);
  const Tensor v_view = cache.v(1, 3);
  REQUIRE(k_view.shape() == Shape{3, n_kv_heads, head_dim});
  CHECK(k_view.is_contiguous());

  // Position 2 holds what we wrote; positions 0 and 1 are still zero.
  for (std::int64_t h = 0; h < n_kv_heads; ++h) {
    for (std::int64_t d = 0; d < head_dim; ++d) {
      CHECK(k_view.f32()[k_view.offset(2, h, d)] == static_cast<float>(100 + h * head_dim + d));
      CHECK(v_view.f32()[v_view.offset(2, h, d)] == static_cast<float>(200 + h * head_dim + d));
      CHECK(k_view.f32()[k_view.offset(0, h, d)] == 0.0f);
    }
  }

  // Layer 0 is untouched: K and V are indexed by layer, not shared.
  const Tensor other_layer = cache.k(0, 3);
  for (std::int64_t i = 0; i < other_layer.numel(); ++i) CHECK(other_layer.f32()[i] == 0.0f);
}

TEST_CASE("KVCache slots are contiguous and writable in place") {
  KVCache cache(1, 4, 2, 3);
  float* k = cache.k_slot(0, 1);
  float* v = cache.v_slot(0, 1);
  CHECK(k != v);  // separate buffers

  for (std::int64_t i = 0; i < 6; ++i) {
    k[i] = static_cast<float>(i);
    v[i] = static_cast<float>(-i);
  }
  const Tensor k_view = cache.k(0, 2);
  CHECK(k_view.f32()[k_view.offset(1, 0, 0)] == 0.0f);
  CHECK(k_view.f32()[k_view.offset(1, 1, 2)] == 5.0f);

  // Consecutive positions are one slot apart: the layout is [pos][head][dim].
  CHECK(cache.k_slot(0, 2) - cache.k_slot(0, 1) == 6);
  // Consecutive layers are max_seq_len slots apart.
  KVCache two_layers(2, 4, 2, 3);
  CHECK(two_layers.k_slot(1, 0) - two_layers.k_slot(0, 0) == 4 * 6);
}

TEST_CASE("KVCache::store does not advance seq_len") {
  KVCache cache(1, 4, 1, 2);
  const std::vector<float> data{1.0f, 2.0f};
  cache.store(0, 0, data.data(), data.data());
  CHECK(cache.seq_len() == 0);  // the model calls set_seq_len() when the pass is done
  cache.set_seq_len(1);
  CHECK(cache.seq_len() == 1);
}

TEST_CASE("KVCache::reset forgets positions without clearing memory") {
  KVCache cache(1, 4, 1, 2);
  const std::vector<float> data{1.0f, 2.0f};
  cache.store(0, 0, data.data(), data.data());
  cache.set_seq_len(1);

  cache.reset();
  CHECK(cache.seq_len() == 0);
  // The bytes are still there — correctness comes from never reading past the
  // length passed to k()/v(), not from zeroing.
  CHECK(cache.k(0, 1).f32()[0] == 1.0f);
}

TEST_CASE("KVCache bounds-checks every access") {
  KVCache cache(2, 4, 1, 2);
  const std::vector<float> data{1.0f, 2.0f};

  CHECK_THROWS_AS(cache.store(2, 0, data.data(), data.data()), std::out_of_range);
  CHECK_THROWS_AS(cache.store(-1, 0, data.data(), data.data()), std::out_of_range);
  CHECK_THROWS_AS(cache.store(0, 4, data.data(), data.data()), std::out_of_range);
  CHECK_THROWS_AS(cache.store(0, -1, data.data(), data.data()), std::out_of_range);
  CHECK_THROWS_AS(cache.store(0, 0, nullptr, data.data()), std::invalid_argument);

  CHECK_THROWS_AS(cache.k_slot(2, 0), std::out_of_range);
  CHECK_THROWS_AS(cache.v_slot(0, 4), std::out_of_range);
  CHECK_THROWS_AS(cache.k(2, 1), std::out_of_range);
  CHECK_THROWS_AS(cache.v(0, 5), std::out_of_range);
  CHECK_THROWS_AS(cache.set_seq_len(5), std::out_of_range);
  CHECK_THROWS_AS(cache.set_seq_len(-1), std::out_of_range);

  // A zero-length view is legal: it is what the first prefill sees.
  CHECK(cache.k(0, 0).shape() == Shape{0, 1, 2});
}

TEST_CASE("a default-constructed KVCache is empty") {
  const KVCache cache;
  CHECK(cache.n_layers() == 0);
  CHECK(cache.max_seq_len() == 0);
  CHECK(cache.seq_len() == 0);
  CHECK(cache.bytes() == 0);
}

// --- BF16 storage (opt-in) ---------------------------------------------------

TEST_CASE("KVCache is F32 unless asked for BF16, which halves it") {
  CHECK(KVCache().dtype() == DType::F32);
  CHECK(KVCache(4, 32, 3, 64).dtype() == DType::F32);

  const KVCache bf16(4, 32, 3, 64, DType::BF16);
  CHECK(bf16.dtype() == DType::BF16);
  CHECK(bf16.bytes() == 2u * 4 * 32 * 3 * 64 * sizeof(std::uint16_t));
  CHECK(bf16.k(1, 5).dtype() == DType::BF16);
  CHECK(bf16.v(1, 5).shape() == Shape{5, 3, 64});
  CHECK(bf16.k(1, 5).is_contiguous());

  ModelConfig cfg;
  cfg.num_hidden_layers = 30;
  cfg.num_key_value_heads = 3;
  cfg.head_dim = 64;
  cfg.max_position_embeddings = 8192;
  CHECK(KVCache::for_model(cfg, 128).dtype() == DType::F32);
  const KVCache from_cfg = KVCache::for_model(cfg, 128, DType::BF16);
  CHECK(from_cfg.dtype() == DType::BF16);
  CHECK(from_cfg.bytes() * 2 == KVCache::for_model(cfg, 128).bytes());

  // Only F32 and BF16.
  for (const DType other : {DType::F16, DType::Q8_0}) {
    CAPTURE(dtype_name(other));
    CHECK_THROWS_AS(KVCache(4, 32, 3, 64, other), std::invalid_argument);
    CHECK_THROWS_AS(KVCache::for_model(cfg, 128, other), std::invalid_argument);
  }
}

TEST_CASE("a BF16 KVCache's store() rounds to the nearest bf16, ties to even") {
  // 1 + 2^-8 is halfway between bf16 neighbours 1 and 1 + 2^-7: even is 1.
  // 1 + 3 * 2^-8 is halfway between 1 + 2^-7 and 1 + 2^-6: even is the latter.
  // Values bf16 holds, infinity and NaN pass through.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> k = {1.0f + 0x1p-8f, 1.0f + 3 * 0x1p-8f, -2.5f, 0.0f, inf, nan};
  const std::vector<float> v = {1.0f + 0x1p-9f, -(1.0f + 0x1.8p-8f), 1e-3f, -0.0f, -inf, 3.0f};
  KVCache cache(2, 4, 2, 3, DType::BF16);
  cache.store(1, 2, k.data(), v.data());
  cache.set_seq_len(3);

  const Tensor kt = cache.k(1, 3);
  const Tensor vt = cache.v(1, 3);
  const auto* kb = kt.data_as<std::uint16_t>() + kt.offset(2, 0, 0);
  const auto* vb = vt.data_as<std::uint16_t>() + vt.offset(2, 0, 0);
  for (std::size_t i = 0; i < k.size(); ++i) {
    CAPTURE(i);
    CHECK(kb[i] == f32_to_bf16(k[i]));
    CHECK(vb[i] == f32_to_bf16(v[i]));
  }
  CHECK(bf16_to_f32(kb[0]) == 1.0f);
  CHECK(bf16_to_f32(kb[1]) == 1.0f + 0x1p-6f);
  CHECK(bf16_to_f32(kb[2]) == -2.5f);
  CHECK(bf16_to_f32(kb[4]) == inf);
  CHECK(std::isnan(bf16_to_f32(kb[5])));
  CHECK(bf16_to_f32(vb[0]) == 1.0f);
  CHECK(bf16_to_f32(vb[1]) == -(1.0f + 0x1p-7f));
  CHECK(std::signbit(bf16_to_f32(vb[3])));

  // Positions 0 and 1 and the other layer are still zero.
  for (std::int64_t i = 0; i < 2 * 2 * 3; ++i) CHECK(kt.data_as<std::uint16_t>()[i] == 0);
  const Tensor other = cache.k(0, 3);
  for (std::int64_t i = 0; i < other.numel(); ++i) CHECK(other.data_as<std::uint16_t>()[i] == 0);
}

TEST_CASE("a BF16 KVCache has no float slots, and bounds-checks store()") {
  KVCache cache(2, 4, 1, 2, DType::BF16);
  CHECK_THROWS_AS(cache.k_slot(0, 0), std::logic_error);
  CHECK_THROWS_AS(cache.v_slot(0, 0), std::logic_error);

  const std::vector<float> data{1.0f, 2.0f};
  CHECK_THROWS_AS(cache.store(2, 0, data.data(), data.data()), std::out_of_range);
  CHECK_THROWS_AS(cache.store(0, 4, data.data(), data.data()), std::out_of_range);
  CHECK_THROWS_AS(cache.store(0, 0, data.data(), nullptr), std::invalid_argument);
  cache.store(0, 3, data.data(), data.data());
  CHECK(cache.seq_len() == 0);  // as for F32: the caller sets the length
}
