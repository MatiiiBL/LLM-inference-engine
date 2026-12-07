// Workflow 06-attention-kv owns this file and test_kv_cache.cpp.
//
// ops::attention is checked three ways:
//   * against ref::attention on random inputs, across head layouts, odd
//     head_dims, strided cache views and contexts long enough to span many
//     key blocks — the cheap, exhaustive comparison;
//   * against PyTorch, on the three oracle cases and on two real layers of
//     the checkpoint, stage by stage (rmsnorm, q/k/v projections, RoPE,
//     attention, o_proj), so a drifting block can be bisected;
//   * through a KVCache, the way the model drives it: a prefill, then decode
//     steps and a continuation, each attending over cache.k(layer, len).
//   * on BF16 K/V (a BF16 KVCache's views): bit for bit what it computes on
//     their widened F32 copies, across the same layouts, at every thread
//     count, and through a BF16 KVCache.
//
// Two cases look inside the kernel (src/attention/attention_kernel.h, as
// tests/paged_kv looks at PagedKeys): that long rows are split, and that
// their splits are spread over the threads, which comparing ops::attention's
// paths with each other cannot show.

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../../src/attention/attention_kernel.h"
#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/thread_invariant.h"
#include "minillm/kv_cache.h"
#include "minillm/ops.h"

using namespace minillm;
using namespace minillm::test;

namespace {

/// An output buffer pre-filled with NaN. Any element the op fails to write
/// survives into the comparison and fails it, which proves "fully
/// overwritten" rather than assuming it.
Tensor nan_filled(const Shape& shape) {
  Tensor t = Tensor::empty(shape);
  float* p = t.f32();
  for (std::int64_t i = 0; i < t.numel(); ++i) p[i] = std::numeric_limits<float>::quiet_NaN();
  return t;
}


/// Fails, naming the first differing element, unless `actual` and `expected`
/// hold the same floats bit for bit. Both must be contiguous.
void check_same_bits(const Tensor& actual, const Tensor& expected, const std::string& label) {
  REQUIRE(actual.numel() == expected.numel());
  const float* a = actual.f32();
  const float* e = expected.f32();
  for (std::int64_t i = 0; i < actual.numel(); ++i) {
    if (std::memcmp(&a[i], &e[i], sizeof(float)) != 0) {
      FAIL_CHECK(label << ": element " << i << " differs in its bits: " << a[i] << " vs "
                       << e[i]);
      return;
    }
  }
}

/// Runs ref:: and ops:: on the same inputs and compares the outputs.
void check_against_ref(const Tensor& q, const Tensor& k, const Tensor& v, std::int64_t start_pos,
                       float scale, const std::string& label) {
  Tensor expected = Tensor::zeros(q.shape());
  Tensor actual = nan_filled(q.shape());
  ref::attention(q, k, v, start_pos, scale, expected);
  ops::attention(q, k, v, start_pos, scale, actual);
  assert_allclose(actual, expected, tol::kAttention, "ops::attention vs ref " + label);
}

// --- real weights, without the loader --------------------------------------
//
// The projection stages need the checkpoint's weights, but the loader belongs
// to workflow 01 and tests/attention does not link it. A .safetensors file is
// an 8-byte little-endian header length, a flat JSON object mapping each name
// to {dtype, shape, data_offsets}, then the raw bytes, so pulling out a few
// named tensors takes a string search rather than a JSON parser. Test-only and
// deliberately strict: anything unexpected throws.

constexpr std::string_view kCheckpoint = "SmolLM2-135M/model.safetensors";

// SmolLM2-135M's config.json values, also recorded in oracle/data/manifest.json.
constexpr float kRmsNormEps = 1e-5f;
constexpr float kRopeTheta = 100000.0f;

class Checkpoint {
 public:
  explicit Checkpoint(const std::filesystem::path& file) : file_(file) {
    std::ifstream in(file_, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + file_.string());
    unsigned char len_bytes[8];
    in.read(reinterpret_cast<char*>(len_bytes), 8);
    std::uint64_t len = 0;
    for (int i = 7; i >= 0; --i) len = (len << 8) | len_bytes[i];
    header_.resize(static_cast<std::size_t>(len));
    in.read(header_.data(), static_cast<std::streamsize>(len));
    if (!in) throw std::runtime_error("truncated safetensors header in " + file_.string());
    data_start_ = 8 + len;
  }

  /// One tensor, converted to an owning contiguous F32 Tensor.
  Tensor get(const std::string& name) const {
    const std::string key = "\"" + name + "\"";
    const std::size_t at = header_.find(key);
    if (at == std::string::npos) throw std::runtime_error("no tensor " + name + " in checkpoint");
    const std::size_t open = header_.find('{', at);
    const std::size_t close = header_.find('}', open);
    const std::string_view entry = std::string_view(header_).substr(open, close - open + 1);

    const std::string dtype = string_field(entry, "dtype", name);
    const std::vector<std::int64_t> dims = int_list_field(entry, "shape", name);
    const std::vector<std::int64_t> offsets = int_list_field(entry, "data_offsets", name);
    if (dims.empty() || dims.size() > 4 || offsets.size() != 2) {
      throw std::runtime_error("unexpected shape or offsets for " + name);
    }

    const Shape shape(dims.data(), static_cast<int>(dims.size()));
    const std::size_t item = dtype == "BF16" ? 2 : dtype == "F32" ? 4 : 0;
    if (item == 0) throw std::runtime_error(name + " has unsupported dtype " + dtype);
    const auto n_bytes = static_cast<std::size_t>(offsets[1] - offsets[0]);
    if (n_bytes != static_cast<std::size_t>(shape.numel()) * item) {
      throw std::runtime_error(name + ": data_offsets do not match the shape");
    }

    std::vector<char> raw(n_bytes);
    std::ifstream in(file_, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(data_start_ + static_cast<std::uint64_t>(offsets[0])));
    in.read(raw.data(), static_cast<std::streamsize>(n_bytes));
    if (!in) throw std::runtime_error("truncated data for " + name);

    Tensor out = Tensor::empty(shape);
    float* dst = out.f32();
    if (item == 4) {
      std::memcpy(dst, raw.data(), n_bytes);
    } else {
      for (std::int64_t i = 0; i < shape.numel(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, raw.data() + i * 2, 2);
        dst[i] = bf16_to_f32(bits);
      }
    }
    return out;
  }

 private:
  /// The text right after `"key":` inside one header entry.
  static std::string_view after_key(std::string_view entry, std::string_view key,
                                    const std::string& name) {
    const std::string quoted = "\"" + std::string(key) + "\"";
    std::size_t at = entry.find(quoted);
    if (at == std::string_view::npos) throw std::runtime_error(name + " has no " + quoted);
    at = entry.find(':', at + quoted.size());
    return entry.substr(at + 1);
  }

  static std::string string_field(std::string_view entry, std::string_view key,
                                  const std::string& name) {
    const std::string_view rest = after_key(entry, key, name);
    const std::size_t open = rest.find('"');
    const std::size_t close = rest.find('"', open + 1);
    return std::string(rest.substr(open + 1, close - open - 1));
  }

  static std::vector<std::int64_t> int_list_field(std::string_view entry, std::string_view key,
                                                  const std::string& name) {
    const std::string_view rest = after_key(entry, key, name);
    const std::size_t open = rest.find('[');
    const std::size_t close = rest.find(']', open);
    const std::string list(rest.substr(open + 1, close - open - 1));
    std::vector<std::int64_t> values;
    const char* p = list.c_str();
    while (*p != '\0') {
      char* end = nullptr;
      const long long v = std::strtoll(p, &end, 10);
      if (end == p) {
        ++p;  // a comma or whitespace
        continue;
      }
      values.push_back(v);
      p = end;
    }
    return values;
  }

  std::filesystem::path file_;
  std::string header_;
  std::uint64_t data_start_ = 0;
};

/// Like MINILLM_SKIP_WITHOUT_ORACLE, for the checkpoint. Returns false (after
/// recording the skip) if it is missing.
bool have_checkpoint() {
  const std::filesystem::path file = models_dir() / kCheckpoint;
  std::error_code ec;
  if (std::filesystem::is_regular_file(file, ec)) return true;
  const std::string reason =
      "missing checkpoint: " + file.string() + " — run `python oracle/generate.py`";
  note_skip(reason);
  MESSAGE("SKIP: " << reason);
  return false;
}

}  // namespace

TEST_CASE("ops::attention agrees with ref::attention at the model's shapes") {
  const float scale = 1.0f / 8.0f;  // 1 / sqrt(64)
  struct Case {
    const char* name;
    std::int64_t n_tokens;
    std::int64_t start_pos;
    std::int64_t n_kv;
  };
  const Case cases[] = {
      {"prefill 8", 8, 0, 8},
      {"decode at 8", 1, 8, 9},
      {"decode at 127", 1, 127, 128},
      {"continuation prefill", 4, 16, 20},
  };

  for (const Case& c : cases) {
    const Tensor q = random_tensor({c.n_tokens, 9, 64}, 401);
    const Tensor k = random_tensor({c.n_kv, 3, 64}, 402);
    const Tensor v = random_tensor({c.n_kv, 3, 64}, 403);
    Tensor expected = Tensor::zeros({c.n_tokens, 9, 64});
    Tensor actual = Tensor::zeros({c.n_tokens, 9, 64});

    ref::attention(q, k, v, c.start_pos, scale, expected);
    ops::attention(q, k, v, c.start_pos, scale, actual);
    assert_allclose(actual, expected, tol::kAttention,
                    std::string("ops::attention vs ref ") + c.name);
  }
}

TEST_CASE("ops::attention is bitwise identical at every thread count") {
  // Threads split (row pair, KV head) units; each unit's output is computed
  // start to finish by one thread, exactly as on one. (Rows long enough to
  // be split along their keys are the case after this one.)
  struct Case {
    const char* name;
    std::int64_t n_tokens;
    std::int64_t n_q_heads;
    std::int64_t n_kv_heads;
    std::int64_t start_pos;
  };
  const Case cases[] = {
      {"prefill", 128, 9, 3, 0},
      {"decode at 191", 1, 9, 3, 191},
      {"1 token, 1 key", 1, 9, 3, 0},
      {"7 tokens after 30", 7, 9, 3, 30},
      {"multi-head, 7 tokens", 7, 4, 4, 5},
      {"decode at 49151", 1, 9, 3, 49151},
      // Rows go in pairs: an odd count leaves row 0 alone, and at 126 the
      // pair (1, 2) has its edge key open a key block.
      {"13 tokens after 126, group 4", 13, 8, 2, 126},
      {"2 tokens after 127, group 2", 2, 4, 2, 127},
  };
  const float scale = 1.0f / 8.0f;
  for (const Case& c : cases) {
    const std::string label = std::string("ops::attention ") + c.name;
    const std::int64_t n_kv = c.start_pos + c.n_tokens;
    const Tensor q = random_tensor({c.n_tokens, c.n_q_heads, 64}, 411);
    const Tensor k = random_tensor({n_kv, c.n_kv_heads, 64}, 412);
    const Tensor v = random_tensor({n_kv, c.n_kv_heads, 64}, 413);
    const Tensor single = check_thread_invariant(label, [&] {
      Tensor out = nan_filled(q.shape());
      ops::attention(q, k, v, c.start_pos, scale, out);
      return out;
    });
    Tensor expected = Tensor::zeros(q.shape());
    ref::attention(q, k, v, c.start_pos, scale, expected);
    assert_allclose(single, expected, tol::kAttention, label + " vs ref");
  }
}

TEST_CASE("ops::attention splits long rows over threads, bitwise the same at every thread count") {
  // A row of 512 keys or more is computed in splits of 256 keys whose
  // partials are folded in order. With fewer (row pair, KV head) units than
  // threads the splits are spread over the threads; otherwise each unit's
  // thread computes them in turn. Both must give the same bits. At threads 1
  // every case below takes the second path; at threads 10 every case takes
  // the first, and all but the 6-unit case already do at 4.
  struct Case {
    const char* name;
    std::int64_t n_tokens;
    std::int64_t n_q_heads;
    std::int64_t n_kv_heads;
    std::int64_t head_dim;
    std::int64_t start_pos;
  };
  const Case cases[] = {
      {"decode at 2047", 1, 9, 3, 64, 2047},
      {"3 rows ending at 2048 keys", 3, 9, 3, 64, 2045},
      {"multi-query decode at 2047", 1, 8, 1, 64, 2047},
      // Two tiles per group (3 + 2) and a head_dim with a scalar tail.
      {"group 5, head_dim 80, decode at 2047", 1, 10, 2, 80, 2047},
      // Every dimension through the scalar loop.
      {"head_dim 17, decode at 2047", 1, 6, 3, 17, 2047},
      // 2001 keys: the last split has 209 keys and ends mid key block.
      {"decode at 2000", 1, 9, 3, 64, 2000},
      // Rows of 511 (not split), 512 (two splits) and 513 keys (three, the
      // last of one key) in one pass: the pair (512, 513), whose second row
      // has one split more, and row 0 alone.
      {"rows of 511 to 513 keys", 3, 4, 1, 64, 510},
      // The pair (511, 512): one row unsplit, the other in two splits.
      {"rows of 510 to 512 keys", 3, 4, 1, 64, 509},
  };
  std::uint64_t seed = 470;
  for (const Case& c : cases) {
    const std::string label = std::string("ops::attention ") + c.name;
    const std::int64_t n_kv = c.start_pos + c.n_tokens;
    const Tensor q = random_tensor({c.n_tokens, c.n_q_heads, c.head_dim}, seed++);
    const Tensor k = random_tensor({n_kv, c.n_kv_heads, c.head_dim}, seed++);
    const Tensor v = random_tensor({n_kv, c.n_kv_heads, c.head_dim}, seed++);
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    const Tensor single = check_thread_invariant(label, [&] {
      Tensor out = nan_filled(q.shape());
      ops::attention(q, k, v, c.start_pos, scale, out);
      return out;
    });
    Tensor expected = Tensor::zeros(q.shape());
    ref::attention(q, k, v, c.start_pos, scale, expected);
    assert_allclose(single, expected, tol::kAttention, label + " vs ref");
  }
}

TEST_CASE("ops::attention: a row of a long pass is bitwise the one-token decode at its position") {
  // Where a row's splits fall depends on its key count alone, so a row
  // computes the same in a pass of 16 rows (24 units of a row pair each,
  // each split row done by one thread) as in a one-token decode (3 units,
  // its splits spread over 4 threads). From 502: rows 0-8 have 503 to 511
  // keys and are not split; rows 9-15, 512 to 518 keys, are; and the pair
  // (8, 9) is one row unsplit, one split. From 1015 every row is split and
  // the pairs start at an even key count, so the pair (1024, 1025) has its
  // second row's edge key in a split of its own.
  struct Restore {
    int threads;
    ~Restore() { set_num_threads(threads); }
  } restore{num_threads()};
  set_num_threads(4);

  const std::int64_t n_tokens = 16;
  for (const std::int64_t start_pos : {502, 1015}) {
    const std::int64_t n_kv = start_pos + n_tokens;
    const Tensor q = random_tensor({n_tokens, 9, 64}, 480);
    const Tensor k = random_tensor({n_kv, 3, 64}, 481);
    const Tensor v = random_tensor({n_kv, 3, 64}, 482);
    Tensor pass = nan_filled(q.shape());
    ops::attention(q, k, v, start_pos, 0.125f, pass);
    for (std::int64_t t = 0; t < n_tokens; ++t) {
      Tensor decode = nan_filled({1, 9, 64});
      ops::attention(q.slice(0, t, 1), k, v, start_pos + t, 0.125f, decode);
      const float* row = pass.f32() + t * 9 * 64;
      CHECK_MESSAGE(std::memcmp(decode.f32(), row, sizeof(float) * 9 * 64) == 0,
                    "row " << t << " (" << start_pos + t + 1 << " keys) differs from the decode");
    }
  }
}

// The split-K cases above compare paths that all ask n_splits() where a
// row's splits are and all fold them with merge_split(): with split-K off,
// or run_split() never taken, they would agree just as well. The two below
// look inside the kernel.

namespace {

namespace ad = minillm::attention_detail;

/// Attention of the one query row q_row ([1, n_q_heads, head_dim]) over keys
/// [0, bounds.back()) of k and v ([n, n_kv_heads, head_dim]), all
/// contiguous, put together by hand from the kernel's pieces: attend_keys()
/// over each range [bounds[c], bounds[c + 1]) a head at a time, the
/// partials folded in order by merge_split() and normalized. bounds
/// {0, n_keys} is the unsplit kernel.
Tensor fold_by_hand(const Tensor& q_row, const Tensor& k, const Tensor& v,
                    const std::vector<std::int64_t>& bounds, float scale) {
  const std::int64_t n_q_heads = q_row.dim(1);
  const std::int64_t head_dim = q_row.dim(2);
  const std::int64_t n_kv_heads = k.dim(1);
  const std::int64_t group = n_q_heads / n_kv_heads;
  const std::int64_t stride = n_kv_heads * head_dim;
  Tensor out = nan_filled(q_row.shape());
  std::vector<float> part(static_cast<std::size_t>(head_dim));
  for (std::int64_t h = 0; h < n_q_heads; ++h) {
    const std::int64_t g = h / group;
    const ad::ContiguousKeys<float> keys{k.f32() + g * head_dim, stride, v.f32() + g * head_dim,
                                         stride};
    const float* q = q_row.f32() + h * head_dim;
    float* o = out.f32() + h * head_dim;
    float max = 0.0f;
    float sum = 0.0f;
    ad::attend_keys<1, 1>(q, 0, keys, bounds[0], bounds[1], false, head_dim, scale,
                          ad::Partial{o, 0, &max, &sum, 0});
    for (std::size_t c = 1; c + 1 < bounds.size(); ++c) {
      float part_max = 0.0f;
      float part_sum = 0.0f;
      ad::attend_keys<1, 1>(q, 0, keys, bounds[c], bounds[c + 1], false, head_dim, scale,
                            ad::Partial{part.data(), 0, &part_max, &part_sum, 0});
      ad::merge_split(max, sum, o, part_max, part_sum, part.data(), head_dim);
    }
    ad::normalize(o, sum, head_dim);
  }
  return out;
}

}  // namespace

TEST_CASE("split-K: a row of 512 keys or more is the fold of its 256-key splits, on both paths") {
  // Each row of each pass must be, bit for bit, the hand fold of keys
  // [0, 256), [256, 512), ... up to its key count, or under 512 keys the
  // unsplit kernel, at every thread count: from 1 thread every unit's
  // splits are computed in turn (attend()), at 10 they are spread over the
  // threads (run_split(), which the case after this one checks is taken).
  // And a split row must differ from the unsplit kernel, which a kernel
  // that stopped splitting would give: the split changes the order of the
  // additions, and over 9 heads of 64 outputs that shows.
  //
  // The geometry is written out rather than read from kSplitKeys and
  // kSplitMinKeys: retuning them changes which rows' bits change, which has
  // to be measured against ref::attention again (tol::kAttention), and this
  // case fails until it is updated with them.
  struct Pass {
    const char* name;
    std::int64_t n_tokens;
    std::int64_t start_pos;
  };
  const Pass passes[] = {
      {"decode at 511 keys, unsplit", 1, 510},
      {"decode at 512 keys, two splits", 1, 511},
      {"decode at 513 keys, the last split one key", 1, 512},
      {"decode at 2001 keys, the last split 209", 1, 2000},
      {"decode at 2048 keys, eight splits", 1, 2047},
      {"rows of 511 to 513 keys", 3, 510},
      // The pair (1024, 1025): its second row's edge key is a split of its own.
      {"rows of 1024 to 1027 keys", 4, 1023},
  };
  const float scale = 0.125f;
  std::uint64_t seed = 1200;
  for (const Pass& p : passes) {
    const std::int64_t n_kv = p.start_pos + p.n_tokens;
    const Tensor q = random_tensor({p.n_tokens, 9, 64}, seed++);
    const Tensor k = random_tensor({n_kv, 3, 64}, seed++);
    const Tensor v = random_tensor({n_kv, 3, 64}, seed++);
    const Tensor out = check_thread_invariant(p.name, [&] {
      Tensor o = nan_filled(q.shape());
      ops::attention(q, k, v, p.start_pos, scale, o);
      return o;
    });
    for (std::int64_t t = 0; t < p.n_tokens; ++t) {
      const std::int64_t n_keys = p.start_pos + t + 1;
      const std::string label = std::string(p.name) + ": row " + std::to_string(t) + " (" +
                                std::to_string(n_keys) + " keys)";
      std::vector<std::int64_t> bounds{0};
      if (n_keys >= 512) {
        for (std::int64_t b = 256; b < n_keys; b += 256) bounds.push_back(b);
      }
      bounds.push_back(n_keys);
      const Tensor row = out.slice(0, t, 1);
      check_same_bits(row, fold_by_hand(q.slice(0, t, 1), k, v, bounds, scale),
                      label + " vs its splits folded by hand");
      if (bounds.size() > 2) {
        const Tensor unsplit = fold_by_hand(q.slice(0, t, 1), k, v, {0, n_keys}, scale);
        CHECK_MESSAGE(std::memcmp(row.f32(), unsplit.f32(), sizeof(float) * 9 * 64) != 0,
                      label << " is the unsplit kernel's, bit for bit");
      }
    }
  }
}

TEST_CASE("split-K: long rows are spread over the threads split by split when units are few") {
  // run() hands the pool its (row pair, KV head) units, or, when they are
  // fewer than the threads and a row has 512 keys or more, every unit's
  // splits of 256 keys (run_split()). It returns how many work items it
  // made. Whichever it is, the output is the same bits.
  struct Case {
    const char* name;
    std::int64_t n_tokens;
    std::int64_t n_kv_heads;  // a group of 3 query heads each
    std::int64_t start_pos;
    int threads;
    std::int64_t items;
  };
  const Case cases[] = {
      // A decode step is one unit per KV head.
      {"decode at 2048 keys, 1 thread", 1, 3, 2047, 1, 3},
      {"decode at 2048 keys, 3 threads", 1, 3, 2047, 3, 3},  // as many units as threads
      {"decode at 2048 keys, 4 threads", 1, 3, 2047, 4, 3 * 8},
      {"decode at 2048 keys, 10 threads", 1, 3, 2047, 10, 3 * 8},
      {"decode at 511 keys, 10 threads", 1, 3, 510, 10, 3},  // no row is split
      {"decode at 512 keys, 10 threads", 1, 3, 511, 10, 3 * 2},
      {"decode at 513 keys, 10 threads", 1, 3, 512, 10, 3 * 3},
      // Units: the pair (512, 513), in 3 splits; row 0 (511) alone, 1 item.
      {"rows of 511 to 513 keys, one KV head, 4 threads", 3, 1, 510, 4, 3 + 1},
      // Units: the pairs (1026, 1027) and (1024, 1025), 5 splits each.
      {"rows of 1024 to 1027 keys, one KV head, 4 threads", 4, 1, 1023, 4, 5 + 5},
      {"rows of 1024 to 1027 keys, one KV head, 2 threads", 4, 1, 1023, 2, 2},
  };
  struct Restore {
    int threads;
    ~Restore() { set_num_threads(threads); }
  } restore{num_threads()};
  const std::int64_t head_dim = 64;
  std::uint64_t seed = 1300;
  for (const Case& c : cases) {
    const std::int64_t n_q_heads = 3 * c.n_kv_heads;
    const std::int64_t n_kv = c.start_pos + c.n_tokens;
    const Tensor q = random_tensor({c.n_tokens, n_q_heads, head_dim}, seed++);
    const Tensor k = random_tensor({n_kv, c.n_kv_heads, head_dim}, seed++);
    const Tensor v = random_tensor({n_kv, c.n_kv_heads, head_dim}, seed++);
    const std::int64_t stride = c.n_kv_heads * head_dim;
    const auto keys_for = [&](std::int64_t g) {
      return ad::ContiguousKeys<float>{k.f32() + g * head_dim, stride, v.f32() + g * head_dim,
                                       stride};
    };
    set_num_threads(c.threads);
    Tensor out = nan_filled(q.shape());
    const std::int64_t items = ad::run(q.f32(), out.f32(), c.n_tokens, n_q_heads, c.n_kv_heads,
                                       head_dim, c.start_pos, 0.125f, keys_for);
    CHECK_MESSAGE(items == c.items,
                  c.name << ": " << items << " work items, expected " << c.items);
    set_num_threads(1);
    Tensor expected = nan_filled(q.shape());
    ops::attention(q, k, v, c.start_pos, 0.125f, expected);
    check_same_bits(out, expected, std::string(c.name) + " vs ops::attention at 1 thread");
  }
}

TEST_CASE("ops::attention agrees with ref::attention across head layouts and lengths") {
  // GQA group sizes 1 (multi-head) through 12, head_dims that are not a
  // multiple of any SIMD width, and contexts from a single key to ~1000 keys.
  struct Case {
    const char* name;
    std::int64_t n_tokens;
    std::int64_t n_q_heads;
    std::int64_t n_kv_heads;
    std::int64_t head_dim;
    std::int64_t start_pos;
    std::int64_t n_kv;
  };
  const Case cases[] = {
      {"single key", 1, 9, 3, 64, 0, 1},
      {"prefill 37", 37, 9, 3, 64, 0, 37},
      {"decode at 1000", 1, 9, 3, 64, 1000, 1001},
      {"continuation at 300, cache longer than needed", 5, 9, 3, 64, 300, 320},
      {"multi-head, group 1", 6, 4, 4, 64, 3, 9},
      {"multi-query, one KV head", 4, 8, 1, 64, 130, 134},
      {"group 9", 3, 18, 2, 32, 140, 143},
      {"group 12", 2, 12, 1, 16, 7, 9},
      {"head_dim 1", 3, 2, 1, 1, 2, 5},
      {"head_dim 5", 4, 6, 2, 5, 0, 4},
      {"head_dim 17", 3, 9, 3, 17, 129, 140},
      {"head_dim 80", 3, 6, 2, 80, 140, 150},
      {"head_dim 128", 2, 8, 2, 128, 255, 257},
  };

  std::uint64_t seed = 410;
  for (const Case& c : cases) {
    const Tensor q = random_tensor({c.n_tokens, c.n_q_heads, c.head_dim}, seed++);
    const Tensor k = random_tensor({c.n_kv, c.n_kv_heads, c.head_dim}, seed++);
    const Tensor v = random_tensor({c.n_kv, c.n_kv_heads, c.head_dim}, seed++);
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    check_against_ref(q, k, v, c.start_pos, scale, c.name);
  }
}

TEST_CASE("ops::attention reads strided and offset KV views") {
  // Two layouts KVCache never hands out but the contract allows: one KV head
  // sliced out of a wider buffer (non-contiguous), and a slice that does not
  // start at the buffer's first head.
  const std::int64_t n_kv = 140;
  const Tensor wide_k = random_tensor({n_kv, 6, 64}, 430);
  const Tensor wide_v = random_tensor({n_kv, 6, 64}, 431);
  const Tensor q = random_tensor({3, 9, 64}, 432);

  for (const std::int64_t first_head : {0, 2, 3}) {
    const Tensor k = wide_k.slice(1, first_head, 3);
    const Tensor v = wide_v.slice(1, first_head, 3);
    REQUIRE_FALSE(k.is_contiguous());
    check_against_ref(q, k, v, 130, 0.125f,
                      "kv heads [" + std::to_string(first_head) + ", " +
                          std::to_string(first_head + 3) + ") of 6");
  }

  // One layer's prefix of a [layer, pos, kv_head, head_dim] buffer, with a
  // single KV head picked out of it: strided along both outer dimensions.
  const Tensor cache = random_tensor({2, 64, 3, 64}, 433);
  const Tensor k = cache.row(1).slice(1, 1, 1);
  const Tensor v = cache.row(0).slice(1, 2, 1);
  REQUIRE_FALSE(k.is_contiguous());
  check_against_ref(random_tensor({2, 4, 64}, 434), k, v, 40, 0.125f, "single head of a layer");
}

TEST_CASE("ops::attention never reads past the causal prefix") {
  // Positions beyond start_pos + n_tokens - 1 are poisoned with NaN. Causality
  // is a loop bound, not a mask: a masked read would turn 0 * NaN into NaN.
  const std::int64_t n_tokens = 4;
  const std::int64_t start_pos = 150;
  const std::int64_t needed = start_pos + n_tokens;
  const std::int64_t n_kv = needed + 40;
  Tensor k = random_tensor({n_kv, 3, 64}, 440);
  Tensor v = random_tensor({n_kv, 3, 64}, 441);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (std::int64_t i = needed * 3 * 64; i < n_kv * 3 * 64; ++i) {
    k.f32()[i] = nan;
    v.f32()[i] = nan;
  }
  const Tensor q = random_tensor({n_tokens, 9, 64}, 442);
  check_against_ref(q, k, v, start_pos, 0.125f, "NaN past the prefix");

  // Within one pass, row t must not see keys of rows after it: each row of a
  // prefill equals a one-token decode at its own position over its own prefix.
  Tensor prefill = nan_filled(q.shape());
  ops::attention(q, k, v, start_pos, 0.125f, prefill);
  for (std::int64_t t = 0; t < n_tokens; ++t) {
    const std::int64_t len = start_pos + t + 1;
    Tensor decode = nan_filled({1, 9, 64});
    ops::attention(q.slice(0, t, 1), k.slice(0, 0, len), v.slice(0, 0, len), start_pos + t,
                   0.125f, decode);
    assert_allclose(decode, prefill.slice(0, t, 1), tol::kAttention,
                    "prefill row " + std::to_string(t) + " vs decode at " +
                        std::to_string(start_pos + t));
  }
}

TEST_CASE("ops::attention prefill: each row is bit for bit a one-row pass at its position") {
  // The kernel takes a prefill's rows two at a time, from the last, so that
  // each K and V vector it loads serves both; row 0 goes alone when the row
  // count is odd. The second row of a pair reads one key the first must not,
  // its own: the causal edge. A row's arithmetic does not depend on the tile
  // it is computed in, so every row of a pass must equal, bit for bit, the
  // pass of that row alone at its own position (a decode step), and both
  // must be close to ref.
  //
  // GQA groups 1 to 4 (4 is a tile of three heads and a tile of one);
  // head_dims of whole slices, of whole and partial slices, with trailing
  // scalar dimensions, and of nothing but those; odd and even row counts;
  // and start positions that make the edge key of some pair the first of a
  // 128-key block (start + t0 + 1 = 128 for the pair (t0, t0 + 1)), the last
  // of one, or neither.
  struct Layout {
    std::int64_t n_q_heads, n_kv_heads, head_dim;
  };
  const Layout layouts[] = {
      {2, 2, 64}, {4, 2, 64}, {9, 3, 64}, {8, 2, 64},  // groups 1, 2, 3, 4
      {3, 3, 5},  {4, 2, 36}, {6, 2, 17}, {8, 2, 80}, {4, 1, 3},
  };
  const std::int64_t row_counts[] = {1, 2, 3, 5, 8, 13};
  const std::int64_t starts[] = {0, 1, 125, 126, 127, 250};

  std::uint64_t seed = 470;
  for (const Layout& l : layouts) {
    for (const std::int64_t n_tokens : row_counts) {
      for (const std::int64_t start_pos : starts) {
        const std::int64_t n_kv = start_pos + n_tokens;
        const Tensor q = random_tensor({n_tokens, l.n_q_heads, l.head_dim}, seed++);
        const Tensor k = random_tensor({n_kv, l.n_kv_heads, l.head_dim}, seed++);
        const Tensor v = random_tensor({n_kv, l.n_kv_heads, l.head_dim}, seed++);
        const float scale = 1.0f / std::sqrt(static_cast<float>(l.head_dim));
        const std::string label =
            "q heads " + std::to_string(l.n_q_heads) + ", kv heads " +
            std::to_string(l.n_kv_heads) + ", head_dim " + std::to_string(l.head_dim) + ", " +
            std::to_string(n_tokens) + " rows after " + std::to_string(start_pos);

        Tensor prefill = nan_filled(q.shape());
        ops::attention(q, k, v, start_pos, scale, prefill);
        Tensor expected = Tensor::zeros(q.shape());
        ref::attention(q, k, v, start_pos, scale, expected);
        assert_allclose(prefill, expected, tol::kAttention, label + ": vs ref");

        for (std::int64_t t = 0; t < n_tokens; ++t) {
          Tensor row = nan_filled({1, l.n_q_heads, l.head_dim});
          ops::attention(q.slice(0, t, 1), k, v, start_pos + t, scale, row);
          check_same_bits(prefill.slice(0, t, 1), row,
                          label + ": row " + std::to_string(t) + " vs the one-row pass");
        }
      }
    }
  }
}

TEST_CASE("ops::attention prefill: no row reads the key of the row after it") {
  // Within a pair, the first row must not see the second row's key. Every
  // key of the pass's own rows scores 32 and every older key 0, so row t's
  // output is, to within e^-32, the plain mean of value rows start_pos ..
  // start_pos + t: one key too many or too few moves it by ~1 / (t + 2).
  // Every position past the pass is NaN, so a read beyond the last row's
  // key shows too. The scores are exact in any summation order.
  const std::int64_t n_tokens = 6;
  const std::int64_t n_q_heads = 8;  // group 4: a tile of three heads and one of one
  const std::int64_t n_kv_heads = 2;
  const std::int64_t head_dim = 64;
  for (const std::int64_t start_pos : {0, 125, 126, 127}) {
    const std::int64_t needed = start_pos + n_tokens;
    const std::int64_t n_kv = needed + 5;
    Tensor q = Tensor::zeros({n_tokens, n_q_heads, head_dim});
    Tensor k = Tensor::zeros({n_kv, n_kv_heads, head_dim});
    Tensor v = random_tensor({n_kv, n_kv_heads, head_dim}, 480 + start_pos);
    for (std::int64_t i = 0; i < q.numel(); ++i) q.f32()[i] = 1.0f;
    for (std::int64_t j = 0; j < needed; ++j) {
      for (std::int64_t g = 0; g < n_kv_heads; ++g) {
        // Keys of the pass's rows score 32 (q . k = 64 * 0.5), older ones 0.
        const float x = j >= start_pos ? 0.5f : 0.0f;
        for (std::int64_t d = 0; d < head_dim; ++d) k.f32()[k.offset(j, g, d)] = x;
      }
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (std::int64_t i = needed * n_kv_heads * head_dim; i < n_kv * n_kv_heads * head_dim; ++i) {
      k.f32()[i] = nan;
      v.f32()[i] = nan;
    }
    const std::string label = "dominant edge keys after " + std::to_string(start_pos);
    check_against_ref(q, k, v, start_pos, 1.0f, label);

    // Each row t weighs keys start_pos .. start_pos + t equally and the rest
    // by e^-32: its output is all but the mean of those value rows.
    Tensor out = nan_filled(q.shape());
    ops::attention(q, k, v, start_pos, 1.0f, out);
    for (std::int64_t t = 0; t < n_tokens; ++t) {
      for (std::int64_t h = 0; h < n_q_heads; ++h) {
        const std::int64_t g = h / (n_q_heads / n_kv_heads);
        for (std::int64_t d = 0; d < head_dim; ++d) {
          double mean = 0.0;
          for (std::int64_t j = start_pos; j <= start_pos + t; ++j) {
            mean += v.f32()[v.offset(j, g, d)];
          }
          mean /= static_cast<double>(t + 1);
          REQUIRE(std::fabs(out.f32()[out.offset(t, h, d)] - mean) < 1e-5);
        }
      }
    }
  }
}

TEST_CASE("ops::attention keeps the softmax stable for large logits") {
  // Large scores are ill-conditioned in float: near 100 one ulp is ~1e-5, and
  // softmax turns an absolute score error into the same relative weight
  // error, so two correct kernels that merely sum a dot product in a
  // different order disagree by ~1e-4. Every score here is therefore exact
  // in any summation order — small-integer q and k, power-of-two scales —
  // which leaves only the softmax itself to compare.
  const std::int64_t n_kv = 600;
  auto small_ints = [](const Shape& shape, std::uint64_t seed) {
    Tensor t = random_tensor_uniform(shape, seed, -3.5f, 3.5f);
    for (std::int64_t i = 0; i < t.numel(); ++i) t.f32()[i] = std::round(t.f32()[i]);
    return t;
  };
  const Tensor v = random_tensor({n_kv, 3, 64}, 452);

  // Scores up to ~+-100: exp() of an unshifted score overflows float.
  check_against_ref(small_ints({2, 9, 64}, 450), small_ints({n_kv, 3, 64}, 451), v, n_kv - 2,
                    0.25f, "scores up to ~100");

  // Scores 0.25 * j, rising with position, so the running max rises in every
  // block and everything accumulated so far must be rescaled; and the mirror
  // image, where the first key dominates and later ones underflow to zero.
  // Only dimension 0 of each key is non-zero, so the dot product is exact.
  Tensor ones = Tensor::empty({1, 9, 64});
  for (std::int64_t i = 0; i < ones.numel(); ++i) ones.f32()[i] = 1.0f;
  Tensor rising = Tensor::zeros({n_kv, 3, 64});
  Tensor falling = Tensor::zeros({n_kv, 3, 64});
  for (std::int64_t j = 0; j < n_kv; ++j) {
    for (std::int64_t g = 0; g < 3; ++g) {
      rising.f32()[rising.offset(j, g, 0)] = 0.25f * static_cast<float>(j);
      falling.f32()[falling.offset(j, g, 0)] = 0.25f * static_cast<float>(n_kv - j);
    }
  }
  check_against_ref(ones, rising, v, n_kv - 1, 1.0f, "rising scores");
  check_against_ref(ones, falling, v, n_kv - 1, 1.0f, "falling scores");
}

TEST_CASE("ops::attention accepts an empty pass") {
  // Zero query rows is a legal no-op, including against an empty cache.
  const Tensor q = Tensor::zeros({0, 9, 64});
  Tensor out = Tensor::zeros({0, 9, 64});
  CHECK_NOTHROW(ops::attention(q, Tensor::zeros({0, 3, 64}), Tensor::zeros({0, 3, 64}), 0,
                               0.125f, out));
  CHECK_NOTHROW(ops::attention(q, Tensor::zeros({5, 3, 64}), Tensor::zeros({5, 3, 64}), 5,
                               0.125f, out));
}

TEST_CASE("ops::attention validates its arguments") {
  const Tensor q = Tensor::zeros({2, 4, 8});
  const Tensor k = Tensor::zeros({4, 2, 8});
  Tensor out = Tensor::zeros({2, 4, 8});

  // Cache too short for start_pos + n_tokens.
  CHECK_THROWS_AS(ops::attention(q, k, k, 3, 1.0f, out), std::invalid_argument);
  // n_q_heads not a multiple of n_kv_heads.
  const Tensor k3 = Tensor::zeros({4, 3, 8});
  CHECK_THROWS_AS(ops::attention(q, k3, k3, 0, 1.0f, out), std::invalid_argument);
  // head_dim mismatch between q and the cache.
  const Tensor k_wide = Tensor::zeros({4, 2, 16});
  CHECK_THROWS_AS(ops::attention(q, k_wide, k_wide, 0, 1.0f, out), std::invalid_argument);
  // out shape must equal q shape.
  Tensor out_wrong = Tensor::zeros({2, 4, 4});
  CHECK_THROWS_AS(ops::attention(q, k, k, 0, 1.0f, out_wrong), std::invalid_argument);
  // negative start_pos.
  CHECK_THROWS_AS(ops::attention(q, k, k, -1, 1.0f, out), std::invalid_argument);

  // Beyond the reference's list: K and V must agree, q and out must be
  // contiguous f32 of rank 3, and a zero-head cache is rejected.
  const Tensor k_long = Tensor::zeros({5, 2, 8});
  CHECK_THROWS_AS(ops::attention(q, k, k_long, 0, 1.0f, out), std::invalid_argument);
  const Tensor q_strided = Tensor::zeros({2, 4, 16}).slice(2, 0, 8);
  REQUIRE_FALSE(q_strided.is_contiguous());
  CHECK_THROWS_AS(ops::attention(q_strided, k, k, 0, 1.0f, out), std::invalid_argument);
  Tensor out_strided = Tensor::zeros({2, 4, 16}).slice(2, 0, 8);
  CHECK_THROWS_AS(ops::attention(q, k, k, 0, 1.0f, out_strided), std::invalid_argument);
  const Tensor q_bf16 = Tensor::zeros({2, 4, 8}, DType::BF16);
  CHECK_THROWS_AS(ops::attention(q_bf16, k, k, 0, 1.0f, out), std::invalid_argument);
  const Tensor q_rank2 = Tensor::zeros({2, 32});
  CHECK_THROWS_AS(ops::attention(q_rank2, k, k, 0, 1.0f, out), std::invalid_argument);
  const Tensor k_no_heads = Tensor::zeros({4, 0, 8});
  CHECK_THROWS_AS(ops::attention(q, k_no_heads, k_no_heads, 0, 1.0f, out),
                  std::invalid_argument);
}

TEST_CASE("ops::attention reads through a KVCache view") {
  // The path the model actually takes: project into the cache, then attend
  // over the prefix the cache hands out.
  const std::int64_t n_layers = 2;
  const std::int64_t max_seq = 16;
  const std::int64_t n_kv_heads = 3;
  const std::int64_t head_dim = 64;
  KVCache cache(n_layers, max_seq, n_kv_heads, head_dim);

  const std::int64_t n_tokens = 5;
  const Tensor k_src = random_tensor({n_tokens, n_kv_heads, head_dim}, 404);
  const Tensor v_src = random_tensor({n_tokens, n_kv_heads, head_dim}, 405);
  for (std::int64_t t = 0; t < n_tokens; ++t) {
    cache.store(1, t, k_src.f32() + t * n_kv_heads * head_dim,
                v_src.f32() + t * n_kv_heads * head_dim);
  }
  cache.set_seq_len(n_tokens);

  const Tensor q = random_tensor({n_tokens, 9, head_dim}, 406);
  Tensor expected = Tensor::zeros({n_tokens, 9, head_dim});
  Tensor actual = Tensor::zeros({n_tokens, 9, head_dim});

  ref::attention(q, k_src, v_src, 0, 0.125f, expected);
  ops::attention(q, cache.k(1, cache.seq_len()), cache.v(1, cache.seq_len()), 0, 0.125f, actual);
  assert_allclose(actual, expected, tol::kAttention, "ops::attention over a KVCache view");
}

TEST_CASE("KVCache round trip: prefill, decode and continuation match raw tensors") {
  // Drives the cache exactly the way Model::forward does — write every new
  // position of every layer, set_seq_len() once per pass, attend over
  // cache.k(layer, len) — and checks each pass against the same computation
  // on plain tensors that hold the full history. Layer 0 is written with
  // store(), layer 1 in place through k_slot()/v_slot(), and the layers get
  // different data so a layer mix-up shows.
  const std::int64_t n_layers = 2;
  const std::int64_t max_seq = 48;
  const std::int64_t n_q_heads = 9;
  const std::int64_t n_kv_heads = 3;
  const std::int64_t head_dim = 64;
  const std::int64_t slot = n_kv_heads * head_dim;
  KVCache cache(n_layers, max_seq, n_kv_heads, head_dim);

  std::vector<Tensor> k_hist;
  std::vector<Tensor> v_hist;
  for (std::int64_t l = 0; l < n_layers; ++l) {
    k_hist.push_back(Tensor::zeros({max_seq, n_kv_heads, head_dim}));
    v_hist.push_back(Tensor::zeros({max_seq, n_kv_heads, head_dim}));
  }

  std::uint64_t seed = 460;
  auto run_pass = [&](std::int64_t n_tokens, const std::string& label) {
    const std::int64_t start_pos = cache.seq_len();
    const std::int64_t len = start_pos + n_tokens;
    for (std::int64_t l = 0; l < n_layers; ++l) {
      const Tensor k_new = random_tensor({n_tokens, n_kv_heads, head_dim}, seed++);
      const Tensor v_new = random_tensor({n_tokens, n_kv_heads, head_dim}, seed++);
      for (std::int64_t t = 0; t < n_tokens; ++t) {
        const float* k_row = k_new.f32() + t * slot;
        const float* v_row = v_new.f32() + t * slot;
        if (l == 0) {
          cache.store(l, start_pos + t, k_row, v_row);
        } else {
          std::memcpy(cache.k_slot(l, start_pos + t), k_row, sizeof(float) * slot);
          std::memcpy(cache.v_slot(l, start_pos + t), v_row, sizeof(float) * slot);
        }
        std::memcpy(k_hist[l].f32() + (start_pos + t) * slot, k_row, sizeof(float) * slot);
        std::memcpy(v_hist[l].f32() + (start_pos + t) * slot, v_row, sizeof(float) * slot);
      }
    }
    cache.set_seq_len(len);

    for (std::int64_t l = 0; l < n_layers; ++l) {
      const Tensor q = random_tensor({n_tokens, n_q_heads, head_dim}, seed++);
      Tensor expected = Tensor::zeros(q.shape());
      Tensor actual = nan_filled(q.shape());
      ref::attention(q, k_hist[l].slice(0, 0, len), v_hist[l].slice(0, 0, len), start_pos, 0.125f,
                     expected);
      ops::attention(q, cache.k(l, cache.seq_len()), cache.v(l, cache.seq_len()), start_pos,
                     0.125f, actual);
      assert_allclose(actual, expected, tol::kAttention,
                      label + " layer " + std::to_string(l) + " at " + std::to_string(start_pos));
    }
  };

  run_pass(7, "prefill");
  for (int i = 0; i < 5; ++i) run_pass(1, "decode");
  run_pass(4, "continuation");
  CHECK(cache.seq_len() == 16);

  // A second sequence after reset(): the first one's 16 positions are still
  // in memory, and a shorter sequence must not see them. Poison them so a
  // stray read cannot go unnoticed.
  cache.reset();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (std::int64_t l = 0; l < n_layers; ++l) {
    for (std::int64_t p = 0; p < 16; ++p) {
      std::fill_n(cache.k_slot(l, p), slot, nan);
      std::fill_n(cache.v_slot(l, p), slot, nan);
    }
  }
  run_pass(3, "prefill after reset");
  run_pass(1, "decode after reset");
  CHECK(cache.seq_len() == 4);
}

// --- BF16 K/V: a BF16 KVCache's views --------------------------------------

namespace {

/// `t` rounded to bf16 (nearest even), as an owning contiguous BF16 tensor of
/// the same shape: what a BF16 KVCache stores for it.
Tensor to_bf16(const Tensor& t) {
  const Tensor src = t.copy_contiguous();
  Tensor out = Tensor::empty(src.shape(), DType::BF16);
  auto* dst = out.data_as<std::uint16_t>();
  for (std::int64_t i = 0; i < src.numel(); ++i) dst[i] = f32_to_bf16(src.f32()[i]);
  return out;
}

/// A BF16 tensor's exact F32 values, contiguous: convert_to_f32 (loader.h),
/// which this test does not link.
Tensor widened(const Tensor& t) {
  const Tensor src = t.copy_contiguous();
  Tensor out = Tensor::empty(src.shape());
  const auto* bits = src.data_as<std::uint16_t>();
  for (std::int64_t i = 0; i < src.numel(); ++i) out.f32()[i] = bf16_to_f32(bits[i]);
  return out;
}

/// Fails, at the first differing element, unless `actual` and `expected` are
/// the same floats bit for bit.
void check_bitwise(const Tensor& actual, const Tensor& expected, const std::string& label) {
  REQUIRE(actual.shape() == expected.shape());
  for (std::int64_t i = 0; i < actual.numel(); ++i) {
    if (std::memcmp(actual.f32() + i, expected.f32() + i, sizeof(float)) != 0) {
      FAIL_CHECK(label << ": element " << i << " is " << actual.f32()[i] << ", expected "
                       << expected.f32()[i] << " bit for bit");
      return;
    }
  }
}

/// ops::attention over BF16 K/V against ops::attention over their widened
/// F32 copies (bit for bit, ops.h) and against ref::attention on those
/// (tol::kAttention).
void check_bf16_kv(const Tensor& q, const Tensor& k, const Tensor& v, std::int64_t start_pos,
                   float scale, const std::string& label) {
  REQUIRE(k.dtype() == DType::BF16);
  const Tensor k32 = widened(k);
  const Tensor v32 = widened(v);
  Tensor actual = nan_filled(q.shape());
  Tensor f32 = nan_filled(q.shape());
  Tensor expected = Tensor::zeros(q.shape());
  ops::attention(q, k, v, start_pos, scale, actual);
  ops::attention(q, k32, v32, start_pos, scale, f32);
  ref::attention(q, k32, v32, start_pos, scale, expected);
  check_bitwise(actual, f32, "bf16 kv " + label + " vs the f32 kernel on its widened values");
  assert_allclose(actual, expected, tol::kAttention, "bf16 kv " + label + " vs ref");
}

}  // namespace

TEST_CASE("ops::attention on BF16 K/V is the F32 kernel on their widened values, bit for bit") {
  // The same layouts as the F32 comparison above: GQA groups 1 to 12, every
  // head_dim class (below one slice, a scalar tail, whole slices), and
  // contexts across several key blocks.
  struct Case {
    const char* name;
    std::int64_t n_tokens;
    std::int64_t n_q_heads;
    std::int64_t n_kv_heads;
    std::int64_t head_dim;
    std::int64_t start_pos;
    std::int64_t n_kv;
  };
  const Case cases[] = {
      {"single key", 1, 9, 3, 64, 0, 1},
      {"prefill 37", 37, 9, 3, 64, 0, 37},
      {"decode at 1000", 1, 9, 3, 64, 1000, 1001},
      {"continuation at 300, cache longer than needed", 5, 9, 3, 64, 300, 320},
      {"multi-head, group 1", 6, 4, 4, 64, 3, 9},
      {"multi-query, one KV head", 4, 8, 1, 64, 130, 134},
      {"group 9", 3, 18, 2, 32, 140, 143},
      {"group 12", 2, 12, 1, 16, 7, 9},
      {"head_dim 1", 3, 2, 1, 1, 2, 5},
      {"head_dim 5", 4, 6, 2, 5, 0, 4},
      {"head_dim 17", 3, 9, 3, 17, 129, 140},
      {"head_dim 80", 3, 6, 2, 80, 140, 150},
      {"head_dim 128", 2, 8, 2, 128, 255, 257},
      // Split rows in pairs: the pair (1024, 1025) has its second row's
      // edge key in a split of its own.
      {"4 rows from 1024 keys, split and paired", 4, 9, 3, 64, 1023, 1027},
  };
  std::uint64_t seed = 470;
  for (const Case& c : cases) {
    const Tensor q = random_tensor({c.n_tokens, c.n_q_heads, c.head_dim}, seed++);
    const Tensor k = to_bf16(random_tensor({c.n_kv, c.n_kv_heads, c.head_dim}, seed++));
    const Tensor v = to_bf16(random_tensor({c.n_kv, c.n_kv_heads, c.head_dim}, seed++));
    check_bf16_kv(q, k, v, c.start_pos, 1.0f / std::sqrt(static_cast<float>(c.head_dim)), c.name);
  }

  // Strided views: some KV heads of a wider BF16 buffer, as for F32.
  const Tensor wide_k = to_bf16(random_tensor({140, 6, 64}, 490));
  const Tensor wide_v = to_bf16(random_tensor({140, 6, 64}, 491));
  const Tensor k = wide_k.slice(1, 2, 3);
  REQUIRE_FALSE(k.is_contiguous());
  check_bf16_kv(random_tensor({3, 9, 64}, 492), k, wide_v.slice(1, 2, 3), 130, 0.125f,
                "kv heads [2, 5) of 6");
}

TEST_CASE("ops::attention on BF16 K/V is bitwise identical at every thread count") {
  // A prefill, a decode, and split rows: a decode at 2048 keys, whose splits
  // are spread over the threads from 4 on, and a 4-row pass of split pairs.
  struct Case {
    std::int64_t start_pos;
    std::int64_t n_tokens;
  };
  for (const Case& c : {Case{0, 128}, Case{191, 1}, Case{2047, 1}, Case{1023, 4}}) {
    const std::int64_t start_pos = c.start_pos;
    const std::int64_t n_tokens = c.n_tokens;
    const std::int64_t n_kv = start_pos + n_tokens;
    const Tensor q = random_tensor({n_tokens, 9, 64}, 493);
    const Tensor k = to_bf16(random_tensor({n_kv, 3, 64}, 494));
    const Tensor v = to_bf16(random_tensor({n_kv, 3, 64}, 495));
    const std::string label = "bf16 kv, " + std::to_string(n_tokens) + " tokens at " +
                              std::to_string(start_pos);
    const Tensor single = check_thread_invariant(label, [&] {
      Tensor out = nan_filled(q.shape());
      ops::attention(q, k, v, start_pos, 0.125f, out);
      return out;
    });
    Tensor f32 = nan_filled(q.shape());
    ops::attention(q, widened(k), widened(v), start_pos, 0.125f, f32);
    check_bitwise(single, f32, label + " vs the f32 kernel");
  }
}

TEST_CASE("ops::attention takes K/V as f32 or bf16, the same for both") {
  const Tensor q = Tensor::zeros({2, 4, 8});
  Tensor out = Tensor::zeros({2, 4, 8});
  const Tensor f32 = Tensor::zeros({4, 2, 8});
  const Tensor bf16 = Tensor::zeros({4, 2, 8}, DType::BF16);
  CHECK_NOTHROW(ops::attention(q, bf16, bf16, 0, 1.0f, out));
  CHECK_THROWS_AS(ops::attention(q, f32, bf16, 0, 1.0f, out), std::invalid_argument);
  CHECK_THROWS_AS(ops::attention(q, bf16, f32, 0, 1.0f, out), std::invalid_argument);
  const Tensor f16 = Tensor::zeros({4, 2, 8}, DType::F16);
  CHECK_THROWS_AS(ops::attention(q, f16, f16, 0, 1.0f, out), std::invalid_argument);
  const Tensor q8_0 = Tensor::zeros({4, 1, 32}, DType::Q8_0);
  const Tensor q32 = Tensor::zeros({2, 4, 32});
  Tensor out32 = Tensor::zeros({2, 4, 32});
  CHECK_THROWS_AS(ops::attention(q32, q8_0, q8_0, 0, 1.0f, out32), std::invalid_argument);
  // The rest of the checks apply to BF16 views as they do to F32 ones.
  CHECK_THROWS_AS(ops::attention(q, bf16, bf16, 3, 1.0f, out), std::invalid_argument);
  const Tensor bf16_rank2 = Tensor::zeros({4, 16}, DType::BF16);
  CHECK_THROWS_AS(ops::attention(q, bf16_rank2, bf16_rank2, 0, 1.0f, out),
                  std::invalid_argument);
  // q and out stay F32 whatever the cache stores.
  const Tensor q_bf16 = Tensor::zeros({2, 4, 8}, DType::BF16);
  CHECK_THROWS_AS(ops::attention(q_bf16, bf16, bf16, 0, 1.0f, out), std::invalid_argument);
}

TEST_CASE("ops::attention through a BF16 KVCache reads what store() rounded, exactly") {
  // A prefill, decode steps and a continuation, as for the F32 cache above:
  // each pass against the F32 kernel over the history rounded to bf16 and
  // widened back, which is what the cache must hold.
  const std::int64_t n_layers = 2;
  const std::int64_t max_seq = 48;
  const std::int64_t n_kv_heads = 3;
  const std::int64_t head_dim = 64;
  const std::int64_t slot = n_kv_heads * head_dim;
  KVCache cache(n_layers, max_seq, n_kv_heads, head_dim, DType::BF16);
  REQUIRE(cache.dtype() == DType::BF16);
  std::vector<Tensor> k_hist;
  std::vector<Tensor> v_hist;
  for (std::int64_t l = 0; l < n_layers; ++l) {
    k_hist.push_back(Tensor::zeros({max_seq, n_kv_heads, head_dim}));
    v_hist.push_back(Tensor::zeros({max_seq, n_kv_heads, head_dim}));
  }

  std::uint64_t seed = 496;
  auto run_pass = [&](std::int64_t n_tokens, const std::string& label) {
    const std::int64_t start_pos = cache.seq_len();
    const std::int64_t len = start_pos + n_tokens;
    for (std::int64_t l = 0; l < n_layers; ++l) {
      const Tensor k_new = random_tensor({n_tokens, n_kv_heads, head_dim}, seed++);
      const Tensor v_new = random_tensor({n_tokens, n_kv_heads, head_dim}, seed++);
      const Tensor k_round = widened(to_bf16(k_new));
      const Tensor v_round = widened(to_bf16(v_new));
      for (std::int64_t t = 0; t < n_tokens; ++t) {
        cache.store(l, start_pos + t, k_new.f32() + t * slot, v_new.f32() + t * slot);
        std::memcpy(k_hist[l].f32() + (start_pos + t) * slot, k_round.f32() + t * slot,
                    sizeof(float) * slot);
        std::memcpy(v_hist[l].f32() + (start_pos + t) * slot, v_round.f32() + t * slot,
                    sizeof(float) * slot);
      }
    }
    cache.set_seq_len(len);

    for (std::int64_t l = 0; l < n_layers; ++l) {
      const Tensor q = random_tensor({n_tokens, 9, head_dim}, seed++);
      const Tensor k = cache.k(l, len);
      REQUIRE(k.dtype() == DType::BF16);
      Tensor actual = nan_filled(q.shape());
      Tensor expected = nan_filled(q.shape());
      ops::attention(q, k, cache.v(l, len), start_pos, 0.125f, actual);
      ops::attention(q, k_hist[l].slice(0, 0, len), v_hist[l].slice(0, 0, len), start_pos,
                     0.125f, expected);
      check_bitwise(actual, expected,
                    label + " layer " + std::to_string(l) + " at " + std::to_string(start_pos));
    }
  };

  run_pass(7, "prefill");
  for (int i = 0; i < 5; ++i) run_pass(1, "decode");
  run_pass(4, "continuation");
  CHECK(cache.seq_len() == 16);
}

TEST_CASE("ops::attention: head_dim 1 over one KV head, values adjacent, keeps every row's bits") {
  // With one KV head of head_dim 1, consecutive keys' values are adjacent
  // floats (or bf16s), and each output is a sum over the keys of one
  // contiguous array: the one layout in which the compiler sees a plain
  // dot product there.
  //
  // BUG found in review, fixed in run_weighted_sum (attention_kernel.h): the
  // head_dim % 4 trailing outputs were a scalar loop over the keys, which
  // release Clang on arm64 vectorizes for that layout as an in-order
  // reduction that rounds each product before adding it, while the loop's
  // scalar remainder fused the multiply-add. Which keys were fused depended
  // on the run's length, so a pair's second row, whose edge key is a run of
  // its own, missed its one-token decode by an ulp or a few (and a paged
  // pass, whose runs end where the block table jumps, missed ops::attention
  // on gather()'s copy: tests/paged_kv). Only release builds vectorize it.
  //
  // Rows from 11 to 1543 keys: unsplit, around the first split (512), and
  // split rows whose pairs end anywhere in a 128-key block; groups of one
  // and three query heads; F32 and BF16 values, which must also stay the
  // F32 kernel on their widened values.
  struct Restore {
    int threads;
    ~Restore() { set_num_threads(threads); }
  } restore{num_threads()};

  const std::int64_t n_tokens = 17;  // row 0 alone, then eight pairs
  std::uint64_t seed = 1100;
  for (const std::int64_t group : {1, 3}) {
    for (const std::int64_t start_pos : {10, 120, 249, 505, 1015, 1270, 1534}) {
      const std::int64_t n_kv = start_pos + n_tokens;
      const Tensor q = random_tensor({n_tokens, group, 1}, seed++);
      const Tensor k32 = random_tensor({n_kv, 1, 1}, seed++);
      const Tensor v32 = random_tensor({n_kv, 1, 1}, seed++);
      const Tensor k16 = to_bf16(k32);
      const Tensor v16 = to_bf16(v32);
      const std::string where = std::to_string(group) + " query heads, " +
                                std::to_string(n_tokens) + " rows after " +
                                std::to_string(start_pos);
      struct Kv {
        const Tensor* k;
        const Tensor* v;
        const char* name;
      };
      std::vector<Tensor> passes;
      for (const Kv& kv : {Kv{&k32, &v32, "f32"}, Kv{&k16, &v16, "bf16"}}) {
        const std::string label = std::string(kv.name) + " kv, " + where;
        const Tensor pass = check_thread_invariant(label, [&] {
          Tensor out = nan_filled(q.shape());
          ops::attention(q, *kv.k, *kv.v, start_pos, 1.0f, out);
          return out;
        });
        set_num_threads(1);
        for (std::int64_t t = 0; t < n_tokens; ++t) {
          Tensor decode = nan_filled({1, group, 1});
          ops::attention(q.slice(0, t, 1), *kv.k, *kv.v, start_pos + t, 1.0f, decode);
          check_same_bits(pass.slice(0, t, 1), decode,
                          label + ": row " + std::to_string(t) + " vs its decode");
        }
        passes.push_back(pass);
      }
      Tensor widened_pass = nan_filled(q.shape());
      ops::attention(q, widened(k16), widened(v16), start_pos, 1.0f, widened_pass);
      check_same_bits(passes[1], widened_pass, "bf16 kv, " + where + " vs the f32 kernel");
      Tensor expected = Tensor::zeros(q.shape());
      ref::attention(q, k32, v32, start_pos, 1.0f, expected);
      assert_allclose(passes[0], expected, tol::kAttention, "f32 kv, " + where + " vs ref");
    }
  }
}

TEST_CASE("ops::attention matches torch") {
  for (const std::string variant : {"small", "model_prefill", "model_decode"}) {
    const std::string base = "ops/attention_" + variant + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "q.npy", base + "k.npy", base + "v.npy",
                                 base + "start_pos.npy", base + "scale.npy", base + "out.npy"});

    const Tensor q = oracle_npy(base + "q.npy").to_tensor();
    const Tensor k = oracle_npy(base + "k.npy").to_tensor();
    const Tensor v = oracle_npy(base + "v.npy").to_tensor();
    const std::vector<std::int64_t> start_pos = oracle_npy(base + "start_pos.npy").as_i64();
    const std::vector<float> scale = oracle_npy(base + "scale.npy").as_f32();
    const Tensor expected = oracle_npy(base + "out.npy").to_tensor();
    REQUIRE(start_pos.size() == 1);
    REQUIRE(scale.size() == 1);

    Tensor actual = Tensor::zeros(expected.shape());
    ops::attention(q, k, v, start_pos[0], scale[0], actual);
    assert_allclose(actual, expected, tol::kAttention, "ops::attention " + variant);
  }
}

TEST_CASE("attention output for a real layer matches transformers") {
  // Stage-by-stage check of one real attention block: feed the golden
  // post-RoPE q/k and v_proj straight into the op and compare the output
  // before o_proj. This isolates the op from the projections.
  for (const std::string layer : {"l0", "l15"}) {
    const std::string base = "attention/" + layer + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "q_rope.npy", base + "k_rope.npy", base + "v_proj.npy",
                                 base + "attn_out.npy"});

    const Tensor q = oracle_npy(base + "q_rope.npy").to_tensor();
    const Tensor k = oracle_npy(base + "k_rope.npy").to_tensor();
    const Tensor v_flat = oracle_npy(base + "v_proj.npy").to_tensor();
    const Tensor expected = oracle_npy(base + "attn_out.npy").to_tensor();

    // v_proj is [n_tokens, n_kv_heads * head_dim]; the op wants it split.
    const Tensor v = v_flat.reshape({k.shape()[0], k.shape()[1], k.shape()[2]});
    const float scale = 1.0f / std::sqrt(static_cast<float>(q.shape()[2]));

    Tensor actual = Tensor::zeros(expected.shape());
    ops::attention(q, k, v, 0, scale, actual);
    assert_allclose(actual, expected, tol::kAttention, "attention block " + layer);
  }
}

TEST_CASE("a real layer decoded token by token through a KVCache matches transformers") {
  // transformers ran the 13-token prompt in one pass. Here the first 9 tokens
  // are a prefill and the last 4 are decode steps, each attending over the
  // cache — the engine's incremental path must land on the same numbers.
  for (const std::string layer : {"l0", "l15"}) {
    const std::string base = "attention/" + layer + "_";
    MINILLM_SKIP_WITHOUT_ORACLE({base + "q_rope.npy", base + "k_rope.npy", base + "v_proj.npy",
                                 base + "attn_out.npy"});

    const Tensor q = oracle_npy(base + "q_rope.npy").to_tensor();
    const Tensor k = oracle_npy(base + "k_rope.npy").to_tensor();
    const Tensor v = oracle_npy(base + "v_proj.npy").to_tensor();
    const Tensor expected = oracle_npy(base + "attn_out.npy").to_tensor();
    const std::int64_t n = q.shape()[0];
    const std::int64_t n_kv_heads = k.shape()[1];
    const std::int64_t head_dim = k.shape()[2];
    const std::int64_t slot = n_kv_heads * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const std::int64_t n_prefill = 9;
    REQUIRE(n > n_prefill);

    KVCache cache(1, n, n_kv_heads, head_dim);
    Tensor actual = nan_filled(expected.shape());
    for (std::int64_t t = 0; t < n_prefill; ++t) {
      cache.store(0, t, k.f32() + t * slot, v.f32() + t * slot);
    }
    cache.set_seq_len(n_prefill);
    Tensor prefill_out = actual.slice(0, 0, n_prefill);
    ops::attention(q.slice(0, 0, n_prefill), cache.k(0, n_prefill), cache.v(0, n_prefill), 0,
                   scale, prefill_out);

    for (std::int64_t t = n_prefill; t < n; ++t) {
      cache.store(0, t, k.f32() + t * slot, v.f32() + t * slot);
      cache.set_seq_len(t + 1);
      Tensor step_out = actual.slice(0, t, 1);
      ops::attention(q.slice(0, t, 1), cache.k(0, t + 1), cache.v(0, t + 1), t, scale, step_out);
    }
    assert_allclose(actual, expected, tol::kAttention, "incremental attention " + layer);
  }
}

TEST_CASE("attention block stages for a real layer match transformers") {
  // The rest of the block around the op, one stage at a time and each fed the
  // golden input of that stage, so a drift is pinned to the stage that caused
  // it: input_layernorm, the q/k/v projections, RoPE, and o_proj. Then the
  // whole block chained from hidden_in, the way the model will run it.
  if (!have_checkpoint()) return;
  const Checkpoint ckpt(models_dir() / kCheckpoint);

  for (const std::string layer : {"l0", "l15"}) {
    const std::string base = "attention/" + layer + "_";
    MINILLM_SKIP_WITHOUT_ORACLE(
        {"attention/positions.npy", base + "hidden_in.npy", base + "normed.npy",
         base + "q_proj.npy", base + "k_proj.npy", base + "v_proj.npy", base + "q_rope.npy",
         base + "k_rope.npy", base + "attn_out.npy", base + "o_proj.npy"});

    const std::string prefix = "model.layers." + layer.substr(1) + ".";
    const Tensor ln_w = ckpt.get(prefix + "input_layernorm.weight");
    const Tensor wq = ckpt.get(prefix + "self_attn.q_proj.weight");
    const Tensor wk = ckpt.get(prefix + "self_attn.k_proj.weight");
    const Tensor wv = ckpt.get(prefix + "self_attn.v_proj.weight");
    const Tensor wo = ckpt.get(prefix + "self_attn.o_proj.weight");

    const std::vector<std::int64_t> positions = oracle_npy("attention/positions.npy").as_i64();
    const Tensor hidden_in = oracle_npy(base + "hidden_in.npy").to_tensor();
    const Tensor normed = oracle_npy(base + "normed.npy").to_tensor();
    const Tensor q_proj = oracle_npy(base + "q_proj.npy").to_tensor();
    const Tensor k_proj = oracle_npy(base + "k_proj.npy").to_tensor();
    const Tensor v_proj = oracle_npy(base + "v_proj.npy").to_tensor();
    const Tensor q_rope = oracle_npy(base + "q_rope.npy").to_tensor();
    const Tensor k_rope = oracle_npy(base + "k_rope.npy").to_tensor();
    const Tensor attn_out = oracle_npy(base + "attn_out.npy").to_tensor();
    const Tensor o_proj = oracle_npy(base + "o_proj.npy").to_tensor();

    const std::int64_t n = hidden_in.shape()[0];
    const Shape q_heads = q_rope.shape();
    const Shape k_heads = k_rope.shape();
    const float scale = 1.0f / std::sqrt(static_cast<float>(q_heads[2]));
    const Tolerance rope_tol = rope_tolerance(positions.back());

    // input_layernorm
    Tensor x = Tensor::zeros(normed.shape());
    ops::rmsnorm(hidden_in, ln_w, kRmsNormEps, x);
    assert_allclose(x, normed, tol::kReduction, layer + " input_layernorm");

    // q/k/v projections, from the golden normed input
    Tensor q = Tensor::zeros(q_proj.shape());
    Tensor k = Tensor::zeros(k_proj.shape());
    Tensor v = Tensor::zeros(v_proj.shape());
    ops::matmul(normed, wq, q);
    ops::matmul(normed, wk, k);
    ops::matmul(normed, wv, v);
    assert_allclose(q, q_proj, tol::kProjection, layer + " q_proj");
    assert_allclose(k, k_proj, tol::kProjection, layer + " k_proj");
    assert_allclose(v, v_proj, tol::kProjection, layer + " v_proj");

    // RoPE, from the golden projections
    Tensor q_rot = q_proj.copy_contiguous().reshape(q_heads);
    Tensor k_rot = k_proj.copy_contiguous().reshape(k_heads);
    ops::rope(q_rot, &k_rot, positions, kRopeTheta);
    assert_allclose(q_rot, q_rope, rope_tol, layer + " q after RoPE");
    assert_allclose(k_rot, k_rope, rope_tol, layer + " k after RoPE");

    // o_proj, from the golden attention output
    Tensor o = Tensor::zeros(o_proj.shape());
    ops::matmul(attn_out.reshape({n, q_heads[1] * q_heads[2]}), wo, o);
    assert_allclose(o, o_proj, tol::kProjection, layer + " o_proj");

    // The whole block from hidden_in, nothing golden in between.
    ops::rmsnorm(hidden_in, ln_w, kRmsNormEps, x);
    ops::matmul(x, wq, q);
    ops::matmul(x, wk, k);
    ops::matmul(x, wv, v);
    Tensor q3 = q.reshape(q_heads);
    Tensor k3 = k.reshape(k_heads);
    ops::rope(q3, &k3, positions, kRopeTheta);
    Tensor a = nan_filled(q_heads);
    ops::attention(q3, k3, v.reshape(k_heads), 0, scale, a);
    ops::matmul(a.reshape({n, q_heads[1] * q_heads[2]}), wo, o);
    assert_allclose(o, o_proj, tol::kProjection, layer + " whole block, chained");
  }
}

// ===========================================================================
// Adversarial softmax inputs
// ===========================================================================
//
// The kernel's online softmax (attention_kernel.h) visits keys in blocks of
// 128 and keeps a running max and sum per head. The cases below aim at the
// places that recurrence can go wrong and a comparison on random inputs
// never reaches: every score equal, a max that first appears in a later
// block, scores so far below the max that exp() underflows, and non-finite
// inputs.
//
// Most of them use exact scores: query head h of a row is the unit vector
// e_i, i = h % group, and key j of KV head g holds the score of head
// g * group + i in dimension i, zeros elsewhere. Every product but one is
// then an exact zero, so each score is exact in any summation order and a
// comparison isolates the softmax itself.

namespace {

/// Key counts around the 128-key block: one key, a partial first block,
/// exactly one block, one key past it, and lengths that end in the scalar
/// tail (length % 4 != 0) of a later block.
constexpr std::int64_t kEdgeLengths[] = {1, 3, 4, 5, 127, 128, 129, 131, 256, 257, 263, 389};

std::string exact(float v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%.9g", static_cast<double>(v));
  return buf;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

struct ExactScores {
  Tensor q;
  Tensor k;
};

/// q [n_tokens, n_q_heads, head_dim] and k [n_kv, n_kv_heads, head_dim] for
/// which head h's score of key j is exactly score(h, j) at scale 1 (see
/// above). Every query row sees the same scores; rows differ only in their
/// causal prefix. Needs head_dim >= n_q_heads / n_kv_heads, and finite
/// scores (0 * inf is NaN).
ExactScores exact_scores(std::int64_t n_tokens, std::int64_t n_q_heads, std::int64_t n_kv_heads,
                         std::int64_t head_dim, std::int64_t n_kv,
                         const std::function<float(std::int64_t, std::int64_t)>& score) {
  const std::int64_t group = n_q_heads / n_kv_heads;
  REQUIRE(head_dim >= group);
  ExactScores s{Tensor::zeros({n_tokens, n_q_heads, head_dim}),
                Tensor::zeros({n_kv, n_kv_heads, head_dim})};
  for (std::int64_t t = 0; t < n_tokens; ++t) {
    for (std::int64_t h = 0; h < n_q_heads; ++h) s.q.f32()[s.q.offset(t, h, h % group)] = 1.0f;
  }
  for (std::int64_t j = 0; j < n_kv; ++j) {
    for (std::int64_t h = 0; h < n_q_heads; ++h) {
      s.k.f32()[s.k.offset(j, h / group, h % group)] = score(h, j);
    }
  }
  return s;
}

/// ops::attention's output, written over NaN.
Tensor ops_out(const Tensor& q, const Tensor& k, const Tensor& v, std::int64_t start_pos,
               float scale) {
  Tensor out = nan_filled(q.shape());
  ops::attention(q, k, v, start_pos, scale, out);
  return out;
}

Tensor ref_out(const Tensor& q, const Tensor& k, const Tensor& v, std::int64_t start_pos,
               float scale) {
  Tensor out = Tensor::zeros(q.shape());
  ref::attention(q, k, v, start_pos, scale, out);
  return out;
}

/// Fails unless out[t, h, :] is v[j, h / group, :] bit for bit.
void check_row_is_v(const Tensor& out, std::int64_t t, std::int64_t h, const Tensor& v,
                    std::int64_t j, std::int64_t group, const std::string& label) {
  const std::int64_t head_dim = out.shape()[2];
  for (std::int64_t d = 0; d < head_dim; ++d) {
    const float got = out.f32()[out.offset(t, h, d)];
    const float want = v.f32()[v.offset(j, h / group, d)];
    if (!same_bits(got, want)) {
      FAIL_CHECK(label << ": row " << t << " head " << h << " dim " << d << " is " << exact(got)
                       << ", expected exactly v[" << j << "] = " << exact(want));
      return;
    }
  }
}

/// One head of an output, [n_tokens, 1, head_dim].
Tensor head_of(const Tensor& out, std::int64_t h) { return out.slice(1, h, 1).copy_contiguous(); }

}  // namespace

TEST_CASE("ops::attention: equal scores weigh every key alike, exactly, across key blocks") {
  // Two ways to make every score equal: a zero query (every score 0) and
  // identical keys (every score the same large dot product, computed by the
  // same instructions). Every weight is then exp(0) = 1 exactly, so the
  // output is the plain mean of the prefix's V rows. With V constant along
  // the keys (small dyadic values, whose sums are exact) it is that constant,
  // bit for bit, however many blocks the prefix spans.
  struct Layout {
    std::int64_t n_q_heads, n_kv_heads, head_dim;
  };
  const Layout layouts[] = {{9, 3, 64}, {6, 2, 17}, {12, 1, 36}};
  std::uint64_t seed = 900;
  for (const Layout& l : layouts) {
    const std::int64_t group = l.n_q_heads / l.n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(l.head_dim));
    for (const std::int64_t len : kEdgeLengths) {
      const std::int64_t n_tokens = std::min<std::int64_t>(len, 3);
      const std::int64_t start_pos = len - n_tokens;
      const std::string label = "q heads " + std::to_string(l.n_q_heads) + ", kv heads " +
                                std::to_string(l.n_kv_heads) + ", head_dim " +
                                std::to_string(l.head_dim) + ", " + std::to_string(len) + " keys";
      const Tensor v = random_tensor({len, l.n_kv_heads, l.head_dim}, ++seed);
      Tensor v_const = Tensor::empty({len, l.n_kv_heads, l.head_dim});
      for (std::int64_t j = 0; j < len; ++j) {
        for (std::int64_t g = 0; g < l.n_kv_heads; ++g) {
          for (std::int64_t d = 0; d < l.head_dim; ++d) {
            v_const.f32()[v_const.offset(j, g, d)] =
                0.25f * static_cast<float>((g * 7 + d) % 9 - 4);
          }
        }
      }

      // The mean of each row's prefix, in double.
      Tensor mean = Tensor::zeros({n_tokens, l.n_q_heads, l.head_dim});
      for (std::int64_t t = 0; t < n_tokens; ++t) {
        const std::int64_t n_keys = start_pos + t + 1;
        for (std::int64_t h = 0; h < l.n_q_heads; ++h) {
          for (std::int64_t d = 0; d < l.head_dim; ++d) {
            double sum = 0.0;
            for (std::int64_t j = 0; j < n_keys; ++j) sum += v.f32()[v.offset(j, h / group, d)];
            mean.f32()[mean.offset(t, h, d)] =
                static_cast<float>(sum / static_cast<double>(n_keys));
          }
        }
      }

      const Tensor zero_q = Tensor::zeros({n_tokens, l.n_q_heads, l.head_dim});
      const Tensor k = random_tensor({len, l.n_kv_heads, l.head_dim}, ++seed);
      // Identical keys, and a query scaled up: scores in the tens.
      Tensor same_k = Tensor::empty({len, l.n_kv_heads, l.head_dim});
      for (std::int64_t j = 0; j < len; ++j) {
        std::memcpy(same_k.f32() + same_k.offset(j, 0, 0), k.f32(),
                    static_cast<std::size_t>(l.n_kv_heads * l.head_dim) * sizeof(float));
      }
      Tensor big_q = random_tensor({n_tokens, l.n_q_heads, l.head_dim}, ++seed);
      for (std::int64_t i = 0; i < big_q.numel(); ++i) big_q.f32()[i] *= 30.0f;

      const std::pair<const char*, const Tensor*> queries[] = {{"zero query", &zero_q},
                                                               {"identical keys", &big_q}};
      for (const auto& [name, q] : queries) {
        const Tensor& keys = q == &zero_q ? k : same_k;
        const std::string what = label + ", " + name;
        assert_allclose(ops_out(*q, keys, v, start_pos, scale), mean, tol::kAttention,
                        what + ": the mean of V");
        check_against_ref(*q, keys, v, start_pos, scale, what);

        const Tensor out = ops_out(*q, keys, v_const, start_pos, scale);
        for (std::int64_t t = 0; t < n_tokens; ++t) {
          for (std::int64_t h = 0; h < l.n_q_heads; ++h) {
            check_row_is_v(out, t, h, v_const, 0, group, what + ", V constant along the keys");
          }
        }
      }
    }
  }
}

TEST_CASE("ops::attention: a max that first appears in a later key block rescales all before it") {
  // Five score profiles, one per query head of a group, so that the heads of
  // one tile disagree about when, and whether, their max grows:
  //   0  every key at -1000 but one, the peak, at 0 in a later block: the
  //      correction underflows to exactly 0, and the earlier blocks' V rows,
  //      1e6 each, must vanish without a trace
  //   1  +30 at every new block: corrections of e^-30, compounded
  //   2  1.0 in block 0, then one ulp more in each later block
  //   3  5 in block 0, 4 in block 1, then 50 at the very last key (the
  //      scalar tail of a partial block, for the longest row)
  //   4  every key at -1000: equal, however negative
  const std::int64_t n_tokens = 4;
  const std::int64_t n_q_heads = 10;  // groups of 5: a tile of 3 and a tile of 2
  const std::int64_t n_kv_heads = 2;
  const std::int64_t head_dim = 33;
  const std::int64_t group = n_q_heads / n_kv_heads;
  std::uint64_t seed = 950;
  for (const std::int64_t len : {129, 131, 257, 263, 300, 389}) {
    const std::int64_t start_pos = len - n_tokens;
    // Past block 0, and seen by at least the last row.
    const std::int64_t peak = std::max<std::int64_t>(128, start_pos);
    const auto score = [&](std::int64_t h, std::int64_t j) -> float {
      switch (h % group) {
        case 0: return j == peak ? 0.0f : -1000.0f;
        case 1: return 30.0f * static_cast<float>(j / 128) + 0.25f * static_cast<float>(j % 7);
        case 2: {
          float s = 1.0f;
          for (std::int64_t b = 0; b < j / 128; ++b) s = std::nextafter(s, 2.0f);
          return s;
        }
        case 3:
          if (j == len - 1) return 50.0f;
          if (j == 3) return 5.0f;
          return j == 140 ? 4.0f : 0.0f;
        default: return -1000.0f;
      }
    };
    const ExactScores s = exact_scores(n_tokens, n_q_heads, n_kv_heads, head_dim, len, score);
    Tensor v = random_tensor({len, n_kv_heads, head_dim}, ++seed);
    // Huge V rows wherever profile 0's weights must end up exactly 0.
    for (std::int64_t j = 0; j < len; ++j) {
      if (j == peak) continue;
      for (std::int64_t g = 0; g < n_kv_heads; ++g) {
        for (std::int64_t d = 0; d < head_dim; ++d) v.f32()[v.offset(j, g, d)] = 1e6f;
      }
    }
    const std::string label = std::to_string(len) + " keys, peak at " + std::to_string(peak);
    check_against_ref(s.q, s.k, v, start_pos, 1.0f, label);

    const Tensor out = ops_out(s.q, s.k, v, start_pos, 1.0f);
    for (std::int64_t t = 0; t < n_tokens; ++t) {
      if (start_pos + t < peak) continue;
      for (std::int64_t h = 0; h < n_q_heads; h += group) {
        check_row_is_v(out, t, h, v, peak, group, label + ", profile 0");
      }
    }
  }
}

TEST_CASE("ops::attention: scores more than 87.34 below the max weigh exactly 0, as documented") {
  // attention_kernel.h: exp4 returns exactly 0 below -87.33654, where e^x
  // leaves the normal floats, rather than a denormal. One KV head per query
  // head and one gap per head: key `top` scores 0 and every other key -gap.
  // The top key sits in block 0, or in a later block that the low keys come
  // before (the correction from their max to 0 then goes through std::exp).
  //
  // With V rows of ordinary size, a gap of 87.34 or more gives the top
  // key's V row bit for bit wherever the top key is, and everything agrees
  // with ref::attention. With the other V rows at 1e35, a weight of ~1e-38
  // per key becomes visible: below the threshold the kernel must then still
  // agree with ref's std::exp, and above it, with the top key in block 0,
  // still give the top row exactly. Between 87.34 and 103.97 ops and ref
  // differ on such V by design (std::exp returns a denormal there), so that
  // pair is not compared. (Not 1e37: 128 such rows overflow the kernel's
  // unnormalized running sum, a limit far outside any real activation.)
  const float flt_max = std::numeric_limits<float>::max();
  const std::vector<float> gaps = {87.0f,  87.3f,  87.33f, 87.34f, 87.4f, 88.0f,
                                   100.0f, 103.9f, 104.0f, 150.0f, 1e4f,  1e30f, flt_max};
  const auto n_heads = static_cast<std::int64_t>(gaps.size());
  const std::int64_t head_dim = 8;
  const std::int64_t n_tokens = 2;
  const std::int64_t len = 300;
  const std::int64_t start_pos = len - n_tokens;
  for (const std::int64_t top : {std::int64_t{0}, std::int64_t{77}, std::int64_t{200}, len - 2}) {
    const auto score = [&](std::int64_t h, std::int64_t j) {
      return j == top ? 0.0f : -gaps[static_cast<std::size_t>(h)];
    };
    const ExactScores s = exact_scores(n_tokens, n_heads, n_heads, head_dim, len, score);
    for (const bool huge : {false, true}) {
      Tensor v = random_tensor({len, n_heads, head_dim}, 960 + static_cast<std::uint64_t>(top));
      if (huge) {
        for (std::int64_t j = 0; j < len; ++j) {
          if (j == top) continue;
          for (std::int64_t i = 0; i < n_heads * head_dim; ++i) {
            v.f32()[j * n_heads * head_dim + i] = 1e35f;
          }
        }
      }
      const std::string label = std::string(huge ? "other V rows 1e35" : "V rows N(0, 1)") +
                                ", top key " + std::to_string(top);
      const Tensor out = ops_out(s.q, s.k, v, start_pos, 1.0f);
      const Tensor expected = ref_out(s.q, s.k, v, start_pos, 1.0f);
      for (std::int64_t h = 0; h < n_heads; ++h) {
        const float gap = gaps[static_cast<std::size_t>(h)];
        const std::string what = label + ", gap " + exact(gap);
        if (gap >= 87.34f && (!huge || top < 128)) {
          for (std::int64_t t = 0; t < n_tokens; ++t) check_row_is_v(out, t, h, v, top, 1, what);
        }
        if (!huge || gap < 87.34f || gap >= 104.0f) {
          assert_allclose(head_of(out, h), head_of(expected, h), tol::kAttention,
                          what + ": ops vs ref");
        }
      }
    }
  }

  // The max at +3e38 and the rest at -3e38: their difference overflows to
  // -inf, whose weight is 0 as well, and the earlier block's correction is
  // exp(-inf) = 0.
  const ExactScores s = exact_scores(1, 1, 1, 4, 200, [](std::int64_t, std::int64_t j) {
    return j == 150 ? 3e38f : -3e38f;
  });
  const Tensor v = random_tensor({200, 1, 4}, 970);
  check_row_is_v(ops_out(s.q, s.k, v, 199, 1.0f), 0, 0, v, 150, 1, "ops, scores of +-3e38");
  check_row_is_v(ref_out(s.q, s.k, v, 199, 1.0f), 0, 0, v, 150, 1, "ref, scores of +-3e38");
}

TEST_CASE("ops::attention: NaN and infinity reach exactly the outputs that read them") {
  // attention_kernel.h documents that NaN propagates through the softmax and
  // that a weight of e^-inf is 0. A non-finite input must therefore spoil
  // exactly the outputs whose formula reads it, in ops and ref alike, and
  // leave every other output as it was, bit for bit:
  //   NaN in q[t, h, d]   ->  out[t, h, :]
  //   NaN in k[j, g, d]   ->  out[t, h, :] for g's heads h and rows t that see j
  //   NaN in v[j, g, d]   ->  out[t, h, d] for g's heads h and rows t that see j
  //   +inf score          ->  as a NaN key: softmax divides inf by inf
  //   -inf score          ->  weight 0, the output stays finite
  //   every score -inf    ->  NaN, 0 / 0, in ops and ref alike
  const std::int64_t n_tokens = 4;
  const std::int64_t n_q_heads = 9;
  const std::int64_t n_kv_heads = 3;
  const std::int64_t head_dim = 64;
  const std::int64_t group = n_q_heads / n_kv_heads;
  const std::int64_t len = 300;
  const std::int64_t start_pos = len - n_tokens;  // row t sees keys [0, 297 + t)
  const float scale = 0.125f;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  Tensor q = random_tensor({n_tokens, n_q_heads, head_dim}, 980);
  // Dimension 0 of every query positive, so that an infinite key element
  // there makes an infinite score of a known sign.
  for (std::int64_t t = 0; t < n_tokens; ++t) {
    for (std::int64_t h = 0; h < n_q_heads; ++h) {
      float& x = q.f32()[q.offset(t, h, 0)];
      x = std::abs(x) + 0.5f;
    }
  }
  const Tensor k = random_tensor({len, n_kv_heads, head_dim}, 981);
  const Tensor v = random_tensor({len, n_kv_heads, head_dim}, 982);
  const Tensor clean = ops_out(q, k, v, start_pos, scale);
  const Tensor clean_ref = ref_out(q, k, v, start_pos, scale);

  /// spoiled(t, h, d): whether out[t, h, d] reads the bad input.
  using Spoiled = std::function<bool(std::int64_t, std::int64_t, std::int64_t)>;
  /// Checks one implementation's output against its clean run: NaN exactly
  /// where `spoiled` says, the clean bits everywhere else.
  const auto check_spoiled = [&](const Tensor& out, const Tensor& before, const Spoiled& spoiled,
                                 const std::string& label) {
    std::int64_t wrong = 0;
    std::string first;
    for (std::int64_t t = 0; t < n_tokens; ++t) {
      for (std::int64_t h = 0; h < n_q_heads; ++h) {
        for (std::int64_t d = 0; d < head_dim; ++d) {
          const float got = out.f32()[out.offset(t, h, d)];
          const bool ok = spoiled(t, h, d)
                              ? std::isnan(got)
                              : same_bits(got, before.f32()[before.offset(t, h, d)]);
          if (!ok && wrong++ == 0) {
            first = "row " + std::to_string(t) + " head " + std::to_string(h) + " dim " +
                    std::to_string(d) + " is " + exact(got);
          }
        }
      }
    }
    CHECK_MESSAGE(wrong == 0, label << ": " << wrong << " outputs wrong; first: " << first);
  };
  const auto both = [&](const Tensor& qq, const Tensor& kk, const Tensor& vv,
                        const Spoiled& spoiled, const std::string& label) {
    check_spoiled(ops_out(qq, kk, vv, start_pos, scale), clean, spoiled, "ops, " + label);
    check_spoiled(ref_out(qq, kk, vv, start_pos, scale), clean_ref, spoiled, "ref, " + label);
  };
  const auto sees = [&](std::int64_t t, std::int64_t j) { return j <= start_pos + t; };

  {  // NaN in one query element: one row of one head, not its tile mates.
    Tensor bad = q.copy_contiguous();
    bad.f32()[bad.offset(2, 4, 10)] = nan;
    both(bad, k, v, [](std::int64_t t, std::int64_t h, std::int64_t) { return t == 2 && h == 4; },
         "NaN in q[2, 4, 10]");
  }
  {  // NaN in one key element, in block 2: rows 1..3 of KV head 1's heads.
    Tensor bad = k.copy_contiguous();
    bad.f32()[bad.offset(297, 1, 5)] = nan;
    both(q, bad, v,
         [&](std::int64_t t, std::int64_t h, std::int64_t) {
           return h / group == 1 && sees(t, 297);
         },
         "NaN in k[297, 1, 5]");
  }
  {  // NaN in one value element: one output dimension.
    Tensor bad = v.copy_contiguous();
    bad.f32()[bad.offset(10, 2, 7)] = nan;
    both(q, k, bad,
         [&](std::int64_t t, std::int64_t h, std::int64_t d) {
           return h / group == 2 && d == 7 && sees(t, 10);
         },
         "NaN in v[10, 2, 7]");
  }
  {  // +inf score at key 150 of KV head 0: inf / inf.
    Tensor bad = k.copy_contiguous();
    bad.f32()[bad.offset(150, 0, 0)] = inf;
    both(q, bad, v, [&](std::int64_t, std::int64_t h, std::int64_t) { return h / group == 0; },
         "+inf in k[150, 0, 0]");
  }
  {  // -inf score at key 150 of KV head 1, in a block with finite scores:
     // weight 0, so the same output as without that key, finite.
    Tensor bad = k.copy_contiguous();
    bad.f32()[bad.offset(150, 1, 0)] = -inf;
    const Tensor out = ops_out(q, bad, v, start_pos, scale);
    const Tensor expected = ref_out(q, bad, v, start_pos, scale);
    for (std::int64_t i = 0; i < out.numel(); ++i) REQUIRE(std::isfinite(out.f32()[i]));
    assert_allclose(out, expected, tol::kAttention, "-inf in k[150, 1, 0]: ops vs ref");
    // Without the key: the same keys and values with key 150 dropped.
    Tensor k_drop = Tensor::empty({len - 1, n_kv_heads, head_dim});
    Tensor v_drop = Tensor::empty({len - 1, n_kv_heads, head_dim});
    const std::size_t row = static_cast<std::size_t>(n_kv_heads * head_dim);
    for (std::int64_t j = 0, o = 0; j < len; ++j) {
      if (j == 150) continue;
      std::memcpy(k_drop.f32() + o * n_kv_heads * head_dim, k.f32() + j * n_kv_heads * head_dim,
                  row * sizeof(float));
      std::memcpy(v_drop.f32() + o * n_kv_heads * head_dim, v.f32() + j * n_kv_heads * head_dim,
                  row * sizeof(float));
      ++o;
    }
    const Tensor dropped = ops_out(q, k_drop, v_drop, start_pos - 1, scale);
    for (std::int64_t h = group; h < 2 * group; ++h) {
      assert_allclose(head_of(out, h), head_of(dropped, h), tol::kAttention,
                      "-inf in k[150, 1, 0]: head " + std::to_string(h) + " vs no key 150");
    }
  }
  {  // Every score -inf: 0 / 0 in both.
    Tensor bad = k.copy_contiguous();
    for (std::int64_t j = 0; j < len; ++j) bad.f32()[bad.offset(j, 2, 0)] = -inf;
    both(q, bad, v, [&](std::int64_t, std::int64_t h, std::int64_t) { return h / group == 2; },
         "-inf in k[:, 2, 0]");
  }
}

TEST_CASE("ops::attention: a leading key block of -inf scores weighs 0, as one -inf key does") {
  // Every score of keys [0, 128), the kernel's whole first block, is -inf;
  // the keys after it are ordinary. softmax gives the -inf keys weight 0
  // (ref::attention does: its max is finite), so the output is attention
  // over keys [128, n) alone, finite.
  //
  // BUG found by this test, fixed in softmax_block (attention_kernel.h):
  // ops::attention, and paged_attention with it, returned NaN here. While
  // every score seen is -inf the running max is -inf too, and the first
  // block's weights were computed as exp(-inf - -inf) = exp(NaN), which no
  // later block can wash out. A single -inf key, or a block that also held a
  // finite score, was fine (the case above).
  const std::int64_t n_q_heads = 6;
  const std::int64_t n_kv_heads = 2;
  const std::int64_t head_dim = 40;
  const float inf = std::numeric_limits<float>::infinity();
  for (const std::int64_t n_lead : {128, 256}) {  // one or two whole leading blocks
    for (const std::int64_t len : {n_lead + 1, n_lead + 77, n_lead + 300}) {
      // Every row sees at least one finite score (a row of nothing but -inf
      // is 0 / 0, NaN, in both: the case above).
      const std::int64_t n_tokens = std::min<std::int64_t>(3, len - n_lead);
      const std::int64_t start_pos = len - n_tokens;
      // Dimension 0 of every query positive, so that -inf there scores -inf.
      Tensor q = random_tensor({n_tokens, n_q_heads, head_dim}, 990);
      for (std::int64_t i = 0; i < q.numel(); i += head_dim) {
        q.f32()[i] = std::abs(q.f32()[i]) + 0.5f;
      }
      Tensor k = random_tensor({len, n_kv_heads, head_dim}, 991);
      const Tensor v = random_tensor({len, n_kv_heads, head_dim}, 992);
      for (std::int64_t j = 0; j < n_lead; ++j) k.f32()[k.offset(j, 1, 0)] = -inf;
      const std::string label = std::to_string(n_lead) + " leading -inf keys of " +
                                std::to_string(len);

      const Tensor out = ops_out(q, k, v, start_pos, 0.125f);
      const Tensor expected = ref_out(q, k, v, start_pos, 0.125f);
      const auto count_non_finite = [](const Tensor& t) {
        std::int64_t n = 0;
        for (std::int64_t i = 0; i < t.numel(); ++i) n += std::isfinite(t.f32()[i]) ? 0 : 1;
        return n;
      };
      REQUIRE(count_non_finite(expected) == 0);
      const std::int64_t non_finite = count_non_finite(out);
      CHECK_MESSAGE(non_finite == 0, label << ": " << non_finite << " of " << out.numel()
                                           << " outputs are not finite");
      assert_allclose(out, expected, tol::kAttention, label + ": ops vs ref");
    }
  }
}

TEST_CASE("ops::attention: a split of -inf scores weighs 0 in the fold, as a block of them does") {
  // A row of 512 keys or more is computed in splits of 256 keys, each a
  // fresh online softmax, whose partials merge_split() folds in split order.
  // A split whose every score is -inf leaves max -inf and sum 0: it is
  // empty, and must weigh 0 in the fold, as its keys do in ref::attention
  // (whose max is finite) and in the unsplit kernel (the case above).
  //
  // BUG found in review, fixed in merge_split (attention_kernel.h): folding
  // two empty partials took their factors as e^(-inf - -inf) = NaN, so a row
  // whose first two splits scored -inf came out NaN, all of it, where ref
  // gives a finite result.
  //
  // The -inf keys cover the first split, the first two, the first three,
  // one or two in the middle, and the last two. Three rows make a pair and
  // a row alone; four rows from 1023 keys make the pair (1024, 1025), whose
  // second row's edge key is a split of its own. Every case also runs at
  // every thread count, so the fold of run_split() (where the 4 units are
  // fewer than the threads) is held to attend()'s, bit for bit.
  const std::int64_t n_q_heads = 6;
  const std::int64_t n_kv_heads = 2;
  const std::int64_t head_dim = 40;
  const float inf = std::numeric_limits<float>::infinity();
  struct Case {
    std::int64_t len;  // keys of the last row
    std::int64_t n_tokens;
    std::int64_t inf_begin;  // keys [inf_begin, inf_end) score -inf for KV head 1
    std::int64_t inf_end;
  };
  const Case cases[] = {
      {900, 3, 0, 256},    // splits [0, 256) [256, 512) [512, 768) [768, n): the first
      {900, 3, 0, 512},    // the first two: the review's case
      {900, 3, 0, 768},    // the first three
      {900, 3, 256, 512},  // the second
      {900, 3, 256, 768},  // the second and third
      {900, 3, 512, 900},  // the last two
      {1027, 4, 0, 512},   // rows of 1024 to 1027 keys
      {1027, 4, 0, 768},
  };
  const auto count_non_finite = [](const Tensor& t) {
    std::int64_t n = 0;
    for (std::int64_t i = 0; i < t.numel(); ++i) n += std::isfinite(t.f32()[i]) ? 0 : 1;
    return n;
  };
  std::uint64_t seed = 1000;
  for (const Case& c : cases) {
    const std::int64_t start_pos = c.len - c.n_tokens;
    // Dimension 0 of every query positive, so that -inf there scores -inf.
    Tensor q = random_tensor({c.n_tokens, n_q_heads, head_dim}, seed++);
    for (std::int64_t i = 0; i < q.numel(); i += head_dim) {
      q.f32()[i] = std::abs(q.f32()[i]) + 0.5f;
    }
    Tensor k = random_tensor({c.len, n_kv_heads, head_dim}, seed++);
    const Tensor v = random_tensor({c.len, n_kv_heads, head_dim}, seed++);
    for (std::int64_t j = c.inf_begin; j < c.inf_end; ++j) k.f32()[k.offset(j, 1, 0)] = -inf;
    const std::string label = "keys [" + std::to_string(c.inf_begin) + ", " +
                              std::to_string(c.inf_end) + ") of " + std::to_string(c.len) +
                              " score -inf, " + std::to_string(c.n_tokens) + " rows";

    const Tensor out =
        check_thread_invariant(label, [&] { return ops_out(q, k, v, start_pos, 0.125f); });
    const Tensor expected = ref_out(q, k, v, start_pos, 0.125f);
    REQUIRE(count_non_finite(expected) == 0);
    const std::int64_t non_finite = count_non_finite(out);
    CHECK_MESSAGE(non_finite == 0, label << ": " << non_finite << " of " << out.numel()
                                         << " outputs are not finite");
    assert_allclose(out, expected, tol::kAttention, label + ": ops vs ref");
  }
}
