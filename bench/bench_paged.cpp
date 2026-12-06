// minillm paged-KV-cache benchmark — owned by the paged-KV workflow.
//
// Two parts (design/spec-decoding-and-paged-kv.md §5):
//
//   * Memory, by block accounting: no model runs, the cache's own counts
//     (PagedKVCacheStats) after the same append / fork / commit calls a
//     generation makes, at SmolLM2's geometry. For batches of requests with
//     a shared prompt (all of one length, or each drawing its own prompt
//     and generation lengths), the KV bytes of a contiguous KVCache
//     preallocated at max_seq_len per sequence, a contiguous cache of
//     exactly each sequence's length, and the paged cache without sharing
//     and with fork() or prefix caching, at block sizes 8, 16 and 32. Then
//     internal fragmentation against block_size for sequences of mixed
//     lengths.
//   * Time, on the model: greedy decode tokens/s through the paged cache
//     against the model's own cache, and a prefill whose prompt begins with
//     a prefix the cache holds against the same prefill from nothing. The
//     contenders' runs are interleaved, one each per round, and the ratio is
//     taken within each round (the machine is shared; see the README's notes
//     on benchmarking); the table shows the best and the median run of each
//     and the median per-round ratio.
//
// Release builds only. The machine is shared: run it niced, at one or two
// threads, e.g.
//
//   nice -n 19 ./build/release/bench/minillm_bench_paged --threads 1
//
// Every measurement ends up on a machine-readable line, as minillm_bench's:
//
//   BENCH {"name":"paged.memory.fork.b8.p256.g128.bs16","threads":1,"value":12.5,"unit":"MiB",...}
//
// Exit status: 0 on success, 1 on any error, 2 when the model directory is
// missing.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "minillm/config.h"
#include "minillm/kv_cache.h"
#include "minillm/model.h"
#include "minillm/ops.h"
#include "minillm/paged_kv_cache.h"
#include "minillm/runtime.h"
#include "minillm/tensor.h"

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define MINILLM_BENCH_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define MINILLM_BENCH_SANITIZED 1
#endif
#endif
#ifndef MINILLM_BENCH_SANITIZED
#define MINILLM_BENCH_SANITIZED 0
#endif

namespace {

namespace fs = std::filesystem;
using namespace minillm;
using Clock = std::chrono::steady_clock;

constexpr int kExitError = 1;
constexpr int kExitNoModel = 2;

/// Why this binary's timings would be meaningless, or nullptr.
constexpr const char* kBuildProblem =
#if MINILLM_BENCH_SANITIZED
    "built with a sanitizer";
#elif !defined(__OPTIMIZE__)
    "built without optimization";
#elif !defined(NDEBUG)
    "built without NDEBUG";
#else
    nullptr;
#endif

struct Options {
  fs::path model_dir = "models/SmolLM2-135M";
  int threads = 1;
  int rounds = 5;
  std::int64_t prompt_tokens = 128;
  std::int64_t decode_tokens = 64;
  std::int64_t max_seq_len = 2048;  ///< the contiguous baseline's per-sequence reservation
  std::vector<std::int64_t> block_sizes = {16};
  std::vector<std::int64_t> memory_block_sizes = {8, 16, 32};
  DType weights = DType::F32;
  bool memory_only = false;
};

constexpr const char* kUsage = R"(usage: minillm_bench_paged [options]

KV memory of the paged cache against contiguous caches (block accounting, no
model run), internal fragmentation against block size, then decode and
prefix-hit prefill timings on the model. Release builds only; the machine is
shared, so run it niced at one or two threads.

options:
  --model-dir DIR        checkpoint directory (default: models/SmolLM2-135M)
  --threads N            kernel threads (default: 1)
  --rounds N             interleaved rounds per timing (default: 5)
  --prompt-tokens N      prompt length for the timings (default: 128)
  --decode-tokens N      greedy decode steps per run (default: 64)
  --block-sizes A,B,...  block sizes timed against the own cache (default: 16)
  --memory-block-sizes A,B,...
                         block sizes for the shared-prompt memory tables
                         (default: 8,16,32)
  --max-seq-len N        the contiguous baseline's reservation per sequence
                         (default: 2048)
  --weights f32|bf16|q8_0  weight format for the timings (default: f32)
  --memory-only          block accounting only; no model run
  --help
)";

std::int64_t parse_int(const std::string& flag, const char* value, std::int64_t lo) {
  char* end = nullptr;
  const long long v = std::strtoll(value, &end, 10);
  if (end == value || *end != '\0' || v < lo) {
    throw std::invalid_argument(flag + ": expected an integer >= " + std::to_string(lo) +
                                ", got '" + value + "'");
  }
  return v;
}

Options parse(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> const char* {
      if (i + 1 >= argc) throw std::invalid_argument(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      std::fputs(kUsage, stdout);
      std::exit(0);
    } else if (arg == "--model-dir") {
      opt.model_dir = value();
    } else if (arg == "--threads") {
      opt.threads = static_cast<int>(parse_int(arg, value(), 1));
    } else if (arg == "--rounds") {
      opt.rounds = static_cast<int>(parse_int(arg, value(), 1));
    } else if (arg == "--prompt-tokens") {
      opt.prompt_tokens = parse_int(arg, value(), 2);
    } else if (arg == "--decode-tokens") {
      opt.decode_tokens = parse_int(arg, value(), 1);
    } else if (arg == "--max-seq-len") {
      opt.max_seq_len = parse_int(arg, value(), 1);
    } else if (arg == "--block-sizes" || arg == "--memory-block-sizes") {
      std::vector<std::int64_t>& sizes =
          arg == "--block-sizes" ? opt.block_sizes : opt.memory_block_sizes;
      sizes.clear();
      std::string list = value();
      std::size_t at = 0;
      while (at <= list.size()) {
        const std::size_t comma = std::min(list.find(',', at), list.size());
        sizes.push_back(parse_int(arg, list.substr(at, comma - at).c_str(), 1));
        at = comma + 1;
      }
    } else if (arg == "--weights") {
      const std::string w = value();
      if (w == "f32") {
        opt.weights = DType::F32;
      } else if (w == "bf16") {
        opt.weights = DType::BF16;
      } else if (w == "q8_0") {
        opt.weights = DType::Q8_0;
      } else {
        throw std::invalid_argument("--weights: expected f32, bf16 or q8_0, got '" + w + "'");
      }
    } else if (arg == "--memory-only") {
      opt.memory_only = true;
    } else {
      throw std::invalid_argument("unknown option '" + arg + "' (see --help)");
    }
  }
  return opt;
}

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

double mib(std::size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string fmt(const char* format, double v) {
  char buf[64];
  std::snprintf(buf, sizeof buf, format, v);
  return buf;
}

/// The machine-readable lines, printed together at the end.
class Report {
 public:
  void add(const std::string& name, int threads, double value, const std::string& unit,
           std::int64_t iterations, const std::vector<double>& samples = {}) {
    std::string line = "BENCH {\"name\":\"" + name + "\",\"threads\":" + std::to_string(threads) +
                       fmt(",\"value\":%.6g", value) + ",\"unit\":\"" + unit +
                       "\",\"iterations\":" + std::to_string(iterations);
    if (!samples.empty()) {
      line += ",\"samples\":" + std::to_string(samples.size()) +
              fmt(",\"min\":%.6g", *std::min_element(samples.begin(), samples.end())) +
              fmt(",\"max\":%.6g", *std::max_element(samples.begin(), samples.end()));
    }
    lines_.push_back(line + "}");
  }
  void print() const {
    std::printf("\n");
    for (const std::string& l : lines_) std::printf("%s\n", l.c_str());
  }

 private:
  std::vector<std::string> lines_;
};

/// Synthetic ids, as minillm_bench uses: no kernel's cost depends on them.
std::vector<std::int32_t> synthetic_ids(std::int64_t n, std::int64_t vocab, std::int64_t salt) {
  std::vector<std::int32_t> ids(static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < ids.size(); ++i) {
    ids[i] = static_cast<std::int32_t>((static_cast<std::int64_t>(i) * 7919 + 13 + salt * 104729) %
                                       vocab);
  }
  return ids;
}

std::int32_t greedy(std::span<const float> logits) {
  const Tensor row = Tensor::wrap(const_cast<float*>(logits.data()),
                                  Shape{static_cast<std::int64_t>(logits.size())});
  return ops::argmax(row);
}

// ---------------------------------------------------------------------------
// Memory: block accounting
// ---------------------------------------------------------------------------

/// A batch of `batch` requests whose prompts share their first `shared`
/// tokens, then have tokens of their own; each request draws how many from
/// [unique_min, unique_max], and how many it generates from [generate_min,
/// generate_max].
struct Scenario {
  const char* name;
  const char* key;  ///< names it in the BENCH lines
  std::int64_t batch;
  std::int64_t shared;
  std::int64_t unique_min;
  std::int64_t unique_max;
  std::int64_t generate_min;
  std::int64_t generate_max;
};

struct Request {
  std::int64_t unique;
  std::int64_t generate;
};

/// The scenario's requests, their lengths drawn from a fixed seed with
/// mt19937_64's raw output, which the standard fixes (the distributions it
/// leaves to the library, which would make the counts differ between libc++
/// and libstdc++).
std::vector<Request> requests(const Scenario& sc) {
  std::mt19937_64 rng(2026);
  const auto draw = [&rng](std::int64_t lo, std::int64_t hi) {
    return lo + static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(hi - lo + 1));
  };
  std::vector<Request> out;
  for (std::int64_t b = 0; b < sc.batch; ++b) {
    const std::int64_t unique = draw(sc.unique_min, sc.unique_max);
    out.push_back({unique, draw(sc.generate_min, sc.generate_max)});
  }
  return out;
}

enum class Scheme { kPaged, kFork, kPrefix };

/// Runs the scenario's appends through a fresh cache under `scheme` and
/// returns the stats once every sequence is at its full length. Nothing is
/// erased, so the blocks in use then are the peak: the smallest pool that
/// serves the batch, which is what the tables report. The pool built here is
/// larger (the no-sharing need plus a block per request), but the keys and
/// values are never written (the counts do not depend on them), so its
/// uninitialized pages stay untouched and cost no memory.
PagedKVCacheStats account(const ModelConfig& cfg, const Scenario& sc, std::int64_t bs,
                          Scheme scheme) {
  const std::vector<Request> reqs = requests(sc);
  std::int64_t n_blocks = 0;
  std::int64_t longest_generation = 0;
  for (const Request& r : reqs) {
    n_blocks += (sc.shared + r.unique + r.generate + bs - 1) / bs + 1;
    longest_generation = std::max(longest_generation, r.generate);
  }
  PagedKVCache cache = PagedKVCache::for_model(cfg, bs, n_blocks, scheme == Scheme::kPrefix);
  const std::vector<std::int32_t> shared = synthetic_ids(sc.shared, cfg.vocab_size, 0);
  std::vector<SeqId> seqs;
  // The prompts, one request at a time, as they arrive.
  for (std::int64_t b = 0; b < sc.batch; ++b) {
    std::vector<std::int32_t> prompt = shared;
    const std::vector<std::int32_t> own =
        synthetic_ids(reqs[static_cast<std::size_t>(b)].unique, cfg.vocab_size, b + 1);
    prompt.insert(prompt.end(), own.begin(), own.end());
    if (scheme == Scheme::kFork && b > 0) {
      seqs.push_back(cache.fork(seqs.front()));  // parallel sampling: the same prompt
      continue;
    }
    const SeqId s = scheme == Scheme::kPrefix ? cache.create_with_prefix(prompt) : cache.create();
    const std::int64_t m = cache.length(s);
    cache.append(s, m, std::span(prompt).subspan(static_cast<std::size_t>(m)));
    cache.commit(s);
    seqs.push_back(s);
  }
  // Generation, round-robin, one token per sequence per step, each until it
  // has generated its own count.
  for (std::int64_t t = 0; t < longest_generation; ++t) {
    for (std::size_t i = 0; i < seqs.size(); ++i) {
      if (t >= reqs[i].generate) continue;
      const SeqId s = seqs[i];
      const std::int32_t tok = static_cast<std::int32_t>((s * 31 + t) % cfg.vocab_size);
      cache.append(s, cache.length(s), std::span(&tok, 1));
      cache.commit(s);
    }
  }
  return cache.stats();
}

void run_memory(const ModelConfig& cfg, const Options& opt, Report& report) {
  const std::size_t bytes_per_pos = 2 * static_cast<std::size_t>(cfg.num_hidden_layers *
                                                                 cfg.num_key_value_heads *
                                                                 cfg.head_dim) *
                                    sizeof(float);
  // The contiguous rows count KVCache's bytes per position; hold that to a
  // real one.
  constexpr std::int64_t kProbe = 16;
  if (KVCache::for_model(cfg, kProbe).bytes() != static_cast<std::size_t>(kProbe) * bytes_per_pos) {
    throw std::logic_error("KVCache stores more or less than 2 x layers x KV heads x head_dim "
                           "floats per position; the contiguous rows would be wrong");
  }
  std::printf("== KV memory: block accounting at the model's geometry (%lld layers x %lld KV heads "
              "x %lld, %.1f KiB per position), no model run ==\n\n",
              static_cast<long long>(cfg.num_hidden_layers),
              static_cast<long long>(cfg.num_key_value_heads),
              static_cast<long long>(cfg.head_dim), static_cast<double>(bytes_per_pos) / 1024.0);

  // Parallel sampling twice: a prompt that ends on a block boundary at every
  // block size, so the forks share whole blocks only, and one that does not,
  // so the first write of every fork but the last copies the shared,
  // partly filled block (more of it, the larger the block).
  const Scenario scenarios[] = {
      {"parallel sampling", "b8.p256.g128", 8, 256, 0, 0, 128, 128},
      {"parallel sampling, prompt off block boundaries", "b8.p250.g128", 8, 250, 0, 0, 128, 128},
      {"shared system prompt", "b16.p544.g64", 16, 512, 32, 32, 64, 64},
      {"mixed lengths, shared system prompt", "mixed.b32.p300", 32, 300, 16, 128, 16, 512},
  };
  for (const Scenario& sc : scenarios) {
    const std::vector<Request> reqs = requests(sc);
    std::int64_t total = 0;
    std::int64_t longest = 0;
    for (const Request& r : reqs) {
      total += sc.shared + r.unique + r.generate;
      longest = std::max(longest, sc.shared + r.unique + r.generate);
    }
    const auto range = [](std::int64_t lo, std::int64_t hi) {
      return lo == hi ? std::to_string(lo) : std::to_string(lo) + " to " + std::to_string(hi);
    };
    std::printf("%s: %lld requests, %lld shared + %s own prompt tokens, %s generated each; %lld "
                "positions in all\n",
                sc.name, static_cast<long long>(sc.batch), static_cast<long long>(sc.shared),
                range(sc.unique_min, sc.unique_max).c_str(),
                range(sc.generate_min, sc.generate_max).c_str(), static_cast<long long>(total));
    std::printf("  %-38s %12s %10s %10s %8s\n", "scheme", "positions", "MiB", "vs exact", "frag");
    const double exact = mib(static_cast<std::size_t>(total) * bytes_per_pos);
    const auto row = [&](const std::string& label, const std::string& name, std::int64_t positions,
                         double frag) {
      const double m = mib(static_cast<std::size_t>(positions) * bytes_per_pos);
      std::printf("  %-38s %12lld %10.1f %9.2fx %7.1f%%\n", label.c_str(),
                  static_cast<long long>(positions), m, m / exact, 100.0 * frag);
      report.add("paged.memory." + name, 1, m, "MiB", 1);
    };
    if (opt.max_seq_len >= longest) {
      row("contiguous, max_seq_len " + std::to_string(opt.max_seq_len) + " each",
          "contiguous_max." + std::string(sc.key), sc.batch * opt.max_seq_len,
          1.0 - static_cast<double>(total) / static_cast<double>(sc.batch * opt.max_seq_len));
    }
    row("contiguous, exact length", "contiguous_exact." + std::string(sc.key), total, 0.0);
    for (const std::int64_t bs : opt.memory_block_sizes) {
      const std::string tag = "." + std::string(sc.key) + ".bs" + std::to_string(bs);
      const auto paged_row = [&](const std::string& label, const std::string& key,
                                 Scheme scheme) {
        const PagedKVCacheStats st = account(cfg, sc, bs, scheme);
        row(label + ", block_size " + std::to_string(bs), key + tag, st.slots_allocated,
            st.internal_fragmentation());
        std::printf("  %-38s %12s sharing factor %.2f, %lld CoW copies, %lld prefix-hit tokens\n",
                    "", "", st.sharing_factor(), static_cast<long long>(st.cow_copies),
                    static_cast<long long>(st.prefix_hit_tokens));
        report.add("paged.sharing_factor." + key + tag, 1, st.sharing_factor(), "x", 1);
      };
      paged_row("paged, no sharing", "paged", Scheme::kPaged);
      if (sc.unique_max == 0) paged_row("paged, fork()", "fork", Scheme::kFork);
      paged_row("paged, prefix caching", "prefix", Scheme::kPrefix);
    }
    std::printf("\n");
  }

  // Internal fragmentation against block size: 32 sequences of lengths
  // drawn uniformly from [64, 1024], no sharing. Drawn from mt19937_64's raw
  // output, as requests() draws, so that the lengths are the same with every
  // standard library.
  std::mt19937_64 rng(2026);
  std::vector<std::int64_t> lengths(32);
  std::int64_t total = 0;
  for (std::int64_t& l : lengths) total += (l = 64 + static_cast<std::int64_t>(rng() % 961));
  std::printf("internal fragmentation: %zu sequences, lengths uniform in [64, 1024], %lld "
              "positions in all\n",
              lengths.size(), static_cast<long long>(total));
  std::printf("  %-38s %12s %10s %8s\n", "scheme", "positions", "MiB", "frag");
  const auto frag_row = [&](const std::string& label, const std::string& key,
                            std::int64_t positions) {
    const double frag = 1.0 - static_cast<double>(total) / static_cast<double>(positions);
    std::printf("  %-38s %12lld %10.1f %7.2f%%\n", label.c_str(), static_cast<long long>(positions),
                mib(static_cast<std::size_t>(positions) * bytes_per_pos), 100.0 * frag);
    report.add("paged.fragmentation." + key, 1, 100.0 * frag, "%", 1);
  };
  frag_row("contiguous, max_seq_len 1024 each", "contiguous_max1024",
           static_cast<std::int64_t>(lengths.size()) * 1024);
  for (const std::int64_t b : {1, 8, 16, 32, 64, 128}) {
    std::int64_t blocks = 0;
    for (const std::int64_t l : lengths) blocks += (l + b - 1) / b;
    PagedKVCache cache = PagedKVCache::for_model(cfg, b, blocks);
    for (const std::int64_t l : lengths) {
      const std::vector<std::int32_t> ids = synthetic_ids(l, cfg.vocab_size, l);
      cache.append(cache.create(), 0, ids);
    }
    const PagedKVCacheStats st = cache.stats();
    frag_row("paged, block_size " + std::to_string(b), "bs" + std::to_string(b),
             st.slots_allocated);
  }
  std::printf("\n");
}

// ---------------------------------------------------------------------------
// Time: the model through the paged cache
// ---------------------------------------------------------------------------

/// Runs `fns` in interleaved rounds (each once per round, after one warm-up
/// round) and returns each one's seconds per round.
std::vector<std::vector<double>> interleaved(const std::vector<std::function<double()>>& fns,
                                             int rounds) {
  for (const auto& f : fns) f();
  std::vector<std::vector<double>> out(fns.size());
  for (int r = 0; r < rounds; ++r) {
    for (std::size_t i = 0; i < fns.size(); ++i) out[i].push_back(fns[i]());
  }
  return out;
}

void run_timings(const Options& opt, Report& report) {
  set_num_threads(opt.threads);
  const std::int64_t ctx = opt.prompt_tokens + opt.decode_tokens;
  Model model = Model::from_dir(opt.model_dir, ctx, opt.weights);
  const ModelConfig& cfg = model.config();
  const std::vector<std::int32_t> prompt = synthetic_ids(opt.prompt_tokens, cfg.vocab_size, 0);
  const char* wname = opt.weights == DType::F32    ? "f32"
                      : opt.weights == DType::BF16 ? "bf16"
                                                   : "q8_0";

  // ---- greedy decode, paged against the own cache ----
  std::printf("== decode: %lld-token prompt, %lld greedy steps, %s weights, %d thread(s), %d "
              "interleaved rounds ==\n\n",
              static_cast<long long>(opt.prompt_tokens), static_cast<long long>(opt.decode_tokens),
              wname, opt.threads, opt.rounds);
  std::vector<std::function<double()>> runs;
  std::vector<std::string> labels;
  runs.push_back([&] {
    model.reset();
    std::span<const float> logits = model.forward(prompt, 0);
    const Clock::time_point t0 = Clock::now();
    for (std::int64_t i = 0; i < opt.decode_tokens; ++i) {
      const std::int32_t next = greedy(logits);
      logits = model.forward(std::span(&next, 1), opt.prompt_tokens + i);
    }
    return seconds_since(t0);
  });
  labels.push_back("own KVCache");
  std::vector<PagedKVCache> caches;
  caches.reserve(opt.block_sizes.size());
  for (const std::int64_t bs : opt.block_sizes) {
    caches.push_back(PagedKVCache::for_model(cfg, bs, (ctx + bs - 1) / bs));
    PagedKVCache* cache = &caches.back();
    runs.push_back([&model, cache, &prompt, &opt] {
      const SeqId s = cache->create();
      std::span<const float> logits = model.forward(*cache, s, prompt, 0);
      const Clock::time_point t0 = Clock::now();
      for (std::int64_t i = 0; i < opt.decode_tokens; ++i) {
        const std::int32_t next = greedy(logits);
        logits = model.forward(*cache, s, std::span(&next, 1), opt.prompt_tokens + i);
      }
      const double t = seconds_since(t0);
      cache->erase(s);
      return t;
    });
    labels.push_back("paged, block_size " + std::to_string(bs));
  }
  const std::vector<std::vector<double>> decode = interleaved(runs, opt.rounds);
  std::printf("  %-26s %12s %14s %16s\n", "", "best tok/s", "median tok/s", "vs own (median)");
  for (std::size_t i = 0; i < runs.size(); ++i) {
    const double best = *std::min_element(decode[i].begin(), decode[i].end());
    const double tps = static_cast<double>(opt.decode_tokens) / best;
    std::vector<double> ratio;  // own time / this time: > 1 means faster than own
    for (int r = 0; r < opt.rounds; ++r) ratio.push_back(decode[0][static_cast<std::size_t>(r)] /
                                                         decode[i][static_cast<std::size_t>(r)]);
    std::vector<double> tps_samples;
    for (const double t : decode[i]) {
      tps_samples.push_back(static_cast<double>(opt.decode_tokens) / t);
    }
    std::printf("  %-26s %12.1f %14.1f %15.3fx\n", labels[i].c_str(), tps, median(tps_samples),
                median(ratio));
    const std::string key = i == 0 ? "own" : "bs" + std::to_string(opt.block_sizes[i - 1]);
    report.add("paged.decode." + key, opt.threads, tps, "tok/s", opt.decode_tokens, tps_samples);
    if (i > 0) {
      report.add("paged.decode.ratio." + key, opt.threads, median(ratio), "x", opt.rounds, ratio);
    }
  }
  std::printf("\n");

  // ---- prefill with and without a prefix-cache hit ----
  // Requests that begin with the prompt another request prefilled, then
  // kSuffix tokens of their own (new for every call, so no call hits what
  // an earlier one computed): from a cache that holds the prompt (prefix
  // caching), or from nothing.
  constexpr std::int64_t kSuffix = 16;
  const std::int64_t bs = opt.block_sizes.front();
  const auto request = [&](std::int64_t salt) {
    std::vector<std::int32_t> r = prompt;
    const std::vector<std::int32_t> own = synthetic_ids(kSuffix, cfg.vocab_size, 1000 + salt);
    r.insert(r.end(), own.begin(), own.end());
    return r;
  };
  const std::int64_t len = opt.prompt_tokens + kSuffix;
  Model prefill_model = Model::from_dir(opt.model_dir, len, opt.weights);
  const std::int64_t pool = 3 * ((len + bs - 1) / bs);
  PagedKVCache warm = PagedKVCache::for_model(cfg, bs, pool, true);
  const SeqId holder = warm.create_with_prefix(prompt);
  prefill_model.forward(warm, holder, prompt, 0);
  PagedKVCache cold = PagedKVCache::for_model(cfg, bs, pool, false);
  std::int64_t calls = 0;
  std::int64_t matched = 0;
  const std::vector<std::vector<double>> prefill = interleaved(
      {[&] {
         const std::vector<std::int32_t> r = request(++calls);
         const SeqId s = cold.create();
         const Clock::time_point t0 = Clock::now();
         greedy(prefill_model.forward(cold, s, r, 0));
         const double t = seconds_since(t0);
         cold.erase(s);
         return t;
       },
       [&] {
         const std::vector<std::int32_t> r = request(++calls);
         const Clock::time_point t0 = Clock::now();
         const SeqId s = warm.create_with_prefix(r);
         matched = warm.length(s);
         const std::span<const std::int32_t> rest =
             std::span(r).subspan(static_cast<std::size_t>(matched));
         greedy(prefill_model.forward(warm, s, rest, matched));
         const double t = seconds_since(t0);
         warm.erase(s);
         return t;
       }},
      opt.rounds);
  std::printf("== prefill of a %lld-token request whose first %lld tokens another request "
              "prefilled (block_size %lld) ==\n\n",
              static_cast<long long>(len), static_cast<long long>(opt.prompt_tokens),
              static_cast<long long>(bs));
  std::vector<double> speedup;
  for (int r = 0; r < opt.rounds; ++r) speedup.push_back(prefill[0][static_cast<std::size_t>(r)] /
                                                         prefill[1][static_cast<std::size_t>(r)]);
  std::vector<double> cold_ms, warm_ms;
  for (const double t : prefill[0]) cold_ms.push_back(1e3 * t);
  for (const double t : prefill[1]) warm_ms.push_back(1e3 * t);
  const double cold_best = *std::min_element(cold_ms.begin(), cold_ms.end());
  const double warm_best = *std::min_element(warm_ms.begin(), warm_ms.end());
  std::printf("  %-38s %10.2f ms  (%lld tokens computed)\n", "no prefix cache", cold_best,
              static_cast<long long>(len));
  std::printf("  %-38s %10.2f ms  (%lld from the cache, %lld computed)\n", "prefix-cache hit",
              warm_best, static_cast<long long>(matched), static_cast<long long>(len - matched));
  std::printf("  %-38s %10.2fx (median per round)\n\n", "time to first token, cold / hit",
              median(speedup));
  report.add("paged.prefill.cold", opt.threads, cold_best, "ms", 1, cold_ms);
  report.add("paged.prefill.prefix_hit", opt.threads, warm_best, "ms", 1, warm_ms);
  report.add("paged.prefill.prefix_hit_speedup", opt.threads, median(speedup), "x", opt.rounds,
             speedup);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options opt = parse(argc, argv);
    if (kBuildProblem != nullptr && !opt.memory_only) {
      std::fprintf(stderr,
                   "minillm_bench_paged: %s; timings would be meaningless. Build the release "
                   "preset, or pass --memory-only.\n",
                   kBuildProblem);
      return kExitError;
    }
    if (!fs::is_regular_file(opt.model_dir / "config.json")) {
      std::fprintf(stderr,
                   "minillm_bench_paged: no config.json in %s; run from the repository root or "
                   "pass --model-dir.\n",
                   opt.model_dir.string().c_str());
      return kExitNoModel;
    }
    const ModelConfig cfg = ModelConfig::from_json_file(opt.model_dir / "config.json");
    Report report;
    run_memory(cfg, opt, report);
    if (!opt.memory_only) run_timings(opt, report);
    report.print();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "minillm_bench_paged: %s\n", e.what());
    return kExitError;
  }
}
