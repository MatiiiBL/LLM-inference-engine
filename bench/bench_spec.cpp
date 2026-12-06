// minillm speculative-decoding benchmark — owned by the speculative-decoding
// workflow.
//
// What it measures (design/spec-decoding-and-paged-kv.md §5), meaningful on
// the release preset only (the binary refuses to run from a sanitizer or
// unoptimized build), in short runs: the machine is shared, so run it under
// nice -n 19 at --threads 1 or 2.
//
//   * generation tokens/s, plain greedy decoding against speculative
//     decoding with each drafter — a Q8_0 copy of the target (DraftModel)
//     and prompt lookup (NgramDraft) — at each draft length k, and the
//     speedup, taken as a ratio within each round
//   * per drafter and k: acceptance rate, tokens per target pass, draft
//     passes per step, and the acceptance rate at each depth
//   * what a pass costs, relative to the target's one-token decode pass:
//     the target's forward_all over m tokens, v(m), and the draft's decode
//     pass, c; and the speedup those predict from the measured tokens and
//     draft passes per step, tokens / (v(m) + drafts * c) per step, to tell
//     a disappointing speedup's cause (acceptance, or pass costs) at a
//     glance
//   * memory: the bytes the Q8_0 draft adds (weights and KV cache, counted
//     exactly), and peak RSS with the target alone and with the draft too
//
// on real prompts, tokenized: a natural-language one, a copy-heavy one (code
// that repeats its own structure), where prompt lookup has something to
// find, and, with --prompts, structured output (JSON records that repeat
// their keys). Every contender runs once per round, interleaved, so that
// drift in the machine's state lands on all of them. Greedy runs are the
// same in every round, so every time is the minimum over rounds: on a
// shared machine the fastest round is the one least disturbed. Sampled runs
// (--temperature > 0) draw a different sample in every round (seed + round,
// the same seed for every contender in it), so a round's time also depends
// on how lucky its sample was with acceptance: the minimum would pick the
// luckiest round, so times are medians over rounds, speedups are medians of
// the per-round ratios, and acceptance is pooled over every round. Two
// speedups are reported, plain time over speculative time:
//   end to end  whole generate() calls, prompt passes included: the target's
//               prefill on both sides, and the Q8_0 draft's own prefill of
//               the prompt on the speculative side
//   decode      the same minus those prompt passes, timed separately in the
//               same round: the steady state the prediction describes
// Every speculative greedy run is also checked against plain greedy
// decoding's ids.
//
// Each measurement prints a row of a human-readable table, and the run ends
// with one machine-readable line per measurement, in minillm_bench's format:
//
//   BENCH {"name":"spec.speedup.q8_0.k4.code","threads":1,"target":"f32","temperature":0,
//          "value":1.31,"unit":"x",...}
//
// Exit status: 0 ok, 1 error, 2 model directory missing.

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/runtime.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"
#include "minillm/tokenizer.h"

// Numbers from a sanitizer build are meaningless, and quoting them is worse
// than not measuring at all, so detect one and refuse to run.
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

/// Why this binary's numbers would be meaningless, or nullptr for a release
/// build.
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

// ---------------------------------------------------------------------------
// Prompts
// ---------------------------------------------------------------------------

struct Prompt {
  const char* name;
  const char* text;
};

/// Prose, which a model rarely copies from its own context.
constexpr Prompt kNatural{
    "prose",
    "The printing press changed Europe in ways its inventor could not have foreseen. Before "
    "Gutenberg, a book was copied by hand, and a library of a few hundred volumes was a "
    "treasure. Within fifty years"};

/// Code that repeats its own structure: what prompt lookup is for.
constexpr Prompt kCopyHeavy{"code",
                            "def mean(values):\n"
                            "    total = 0.0\n"
                            "    count = 0\n"
                            "    for value in values:\n"
                            "        total += value\n"
                            "        count += 1\n"
                            "    return total / count\n"
                            "\n"
                            "\n"
                            "def mean_of_squares(values):\n"
                            "    total = 0.0\n"
                            "    count = 0\n"};

/// Structured output: records that repeat their keys, as an extraction or
/// tool-calling answer does.
constexpr Prompt kStructured{"json",
                             "[\n"
                             "  {\"id\": 1, \"name\": \"Alice\", \"city\": \"Paris\", "
                             "\"role\": \"engineer\"},\n"
                             "  {\"id\": 2, \"name\": \"Bob\", \"city\": \"Berlin\", "
                             "\"role\": \"designer\"},\n"
                             "  {\"id\": 3, \"name\": \"Carol\", \"city\": \"Madrid\", "
                             "\"role\": \"manager\"},\n"
                             "  {\"id\": 4, \"name\": \""};

constexpr Prompt kPrompts[] = {kNatural, kCopyHeavy, kStructured};

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

struct Options {
  fs::path model_dir = "models/SmolLM2-135M";
  int threads = 1;
  std::int64_t tokens = 64;
  int rounds = 3;
  std::vector<std::int64_t> ks = {1, 2, 4, 8};
  DType target_dtype = DType::F32;
  float temperature = 0.0f;
  std::string drafters = "q8_0,ngram";
  std::vector<std::string> prompts = {"prose", "code"};
  bool allow_debug_build = false;
};

constexpr const char* kUsage = R"(usage: minillm_bench_spec [options]

Plain against speculative decoding on SmolLM2: tokens/s and speedup per
drafter (a Q8_0 copy of the target, n-gram prompt lookup) and draft length
k, acceptance rates, the draft's relative cost, and peak RSS. Short runs:
on a shared machine, run it as

  nice -n 19 ./build/release/bench/minillm_bench_spec --threads 1

options:
  --model-dir DIR      checkpoint directory (default: models/SmolLM2-135M)
  --threads N          kernel threads, 1 or more (default: 1)
  --tokens N           tokens generated per run (default: 64)
  --rounds N           timed runs of every contender, interleaved (default: 3)
  --k N[,N...]         draft lengths, each in [1, 31] (default: 1,2,4,8)
  --target f32|bf16    the target's weights (default: f32)
  --drafters LIST      q8_0, ngram or both (default: q8_0,ngram)
  --prompts LIST       prose, code and/or json (default: prose,code)
  --temperature T      0 is greedy (default); > 0 samples, a different
                       sample each round (seeds 43, 44, ...), and the ids
                       are then not checked against plain decoding's; times
                       are then medians over rounds, not minimums
  --allow-debug-build  run even from a sanitizer or unoptimized build, to
                       smoke-test this program; its numbers are meaningless
  -h, --help           this text

exit status: 0 ok, 1 error, 2 model directory missing
)";

std::int64_t parse_int(std::string_view flag, const std::string& text, std::int64_t min,
                       std::int64_t max) {
  char* end = nullptr;
  const long long v = std::strtoll(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0' || v < min || v > max) {
    throw std::invalid_argument(std::string(flag) + " needs an integer in [" +
                                std::to_string(min) + ", " + std::to_string(max) + "], got '" +
                                text + "'");
  }
  return v;
}

/// Returns an exit status if the program should stop.
std::optional<int> parse_options(int argc, char** argv, Options& opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(arg) + " needs a value");
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      std::fputs(kUsage, stdout);
      return 0;
    } else if (arg == "--model-dir") {
      opt.model_dir = value();
    } else if (arg == "--threads") {
      opt.threads = static_cast<int>(parse_int(arg, value(), 1, 1024));
    } else if (arg == "--tokens") {
      opt.tokens = parse_int(arg, value(), 2, 4096);
    } else if (arg == "--rounds") {
      opt.rounds = static_cast<int>(parse_int(arg, value(), 1, 100));
    } else if (arg == "--k") {
      opt.ks.clear();
      std::string list = value();
      for (;;) {
        const std::size_t comma = list.find(',');
        opt.ks.push_back(
            parse_int(arg, list.substr(0, comma), 1, Model::kMaxForwardAllTokens - 1));
        if (comma == std::string::npos) break;
        list.erase(0, comma + 1);
      }
    } else if (arg == "--target") {
      const std::string v = value();
      if (v == "f32") {
        opt.target_dtype = DType::F32;
      } else if (v == "bf16") {
        opt.target_dtype = DType::BF16;
      } else {
        throw std::invalid_argument("--target takes f32 or bf16, got '" + v + "'");
      }
    } else if (arg == "--drafters") {
      opt.drafters = value();
      for (std::string_view rest = opt.drafters; !rest.empty();) {
        const std::size_t comma = rest.find(',');
        const std::string_view item = rest.substr(0, comma);
        if (item != "q8_0" && item != "ngram") {
          throw std::invalid_argument("--drafters takes q8_0 and/or ngram, got '" +
                                      std::string(item) + "'");
        }
        rest = comma == std::string_view::npos ? std::string_view() : rest.substr(comma + 1);
      }
    } else if (arg == "--prompts") {
      opt.prompts.clear();
      const std::string list = value();
      for (std::string_view rest = list;;) {
        const std::size_t comma = rest.find(',');
        const std::string_view item = rest.substr(0, comma);
        if (std::none_of(std::begin(kPrompts), std::end(kPrompts),
                         [&](const Prompt& p) { return item == p.name; })) {
          throw std::invalid_argument("--prompts takes prose, code and/or json, got '" +
                                      std::string(item) + "'");
        }
        opt.prompts.emplace_back(item);
        if (comma == std::string_view::npos) break;
        rest = rest.substr(comma + 1);
      }
    } else if (arg == "--temperature") {
      const std::string v = value();
      char* end = nullptr;
      opt.temperature = std::strtof(v.c_str(), &end);
      if (end == v.c_str() || *end != '\0' || !std::isfinite(opt.temperature)) {
        throw std::invalid_argument("--temperature needs a number, got '" + v + "'");
      }
    } else if (arg == "--allow-debug-build") {
      opt.allow_debug_build = true;
    } else {
      throw std::invalid_argument("unknown option '" + std::string(arg) + "' (see --help)");
    }
  }
  return std::nullopt;
}

bool wants(const Options& opt, std::string_view drafter) {
  return opt.drafters.find(drafter) != std::string::npos;
}

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

[[gnu::format(printf, 1, 2)]] std::string strprintf(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  return buf;
}

double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

/// One machine-readable result line, as minillm_bench prints them. Every
/// value here is already a minimum or median over rounds (or a count), so
/// none carries minillm_bench's samples/min/max fields; each carries the
/// target's weight format and the temperature instead, so that the lines of
/// several runs can share one file.
struct Measurement {
  std::string name;
  double value = 0.0;
  std::string unit;
  std::int64_t iterations = 0;
};

class Report {
 public:
  Report(int threads, std::string target, float temperature)
      : threads_(threads), target_(std::move(target)), temperature_(temperature) {}

  void add_value(std::string name, double value, std::string unit, std::int64_t iterations = 1) {
    results_.push_back({std::move(name), value, std::move(unit), iterations});
  }

  void print_machine_lines() const {
    for (const Measurement& m : results_) {
      std::printf("BENCH {\"name\":\"%s\",\"threads\":%d,\"target\":\"%s\",\"temperature\":%g,"
                  "\"value\":%.6g,\"unit\":\"%s\",\"iterations\":%lld}\n",
                  m.name.c_str(), threads_, target_.c_str(), static_cast<double>(temperature_),
                  m.value, m.unit.c_str(), static_cast<long long>(m.iterations));
    }
  }

 private:
  int threads_;
  std::string target_;
  float temperature_;
  std::vector<Measurement> results_;
};

/// Peak resident set size of this process so far, in MiB.
double peak_rss_mib() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
  return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);  // bytes on macOS
#else
  return static_cast<double>(usage.ru_maxrss) / 1024.0;  // kilobytes on Linux
#endif
}

// ---------------------------------------------------------------------------
// The contenders
// ---------------------------------------------------------------------------

/// Plain generation as src/cli/generate.h runs it: a prefill of the whole
/// prompt, then one forward() per token, each id from Sampler::sample.
/// Stores how long the prefill took in `prefill_s`, if given.
std::vector<std::int32_t> plain_generate(Model& model, Sampler& sampler,
                                         std::span<const std::int32_t> prompt,
                                         std::int64_t tokens, double* prefill_s = nullptr) {
  std::vector<std::int32_t> history(prompt.begin(), prompt.end());
  std::vector<std::int32_t> ids;
  std::vector<float> scratch;
  const Clock::time_point t0 = Clock::now();
  model.reset();
  std::span<const float> logits = model.forward(prompt, 0);
  if (prefill_s != nullptr) *prefill_s = seconds_since(t0);
  for (;;) {
    scratch.assign(logits.begin(), logits.end());
    const std::int32_t id = sampler.sample(scratch, history);
    ids.push_back(id);
    history.push_back(id);
    if (static_cast<std::int64_t>(ids.size()) == tokens) break;
    logits = model.forward(std::span(&id, 1), model.kv_cache().seq_len());
  }
  return ids;
}

/// One speculative configuration: a drafter at one k.
struct Speculative {
  std::string drafter;
  std::int64_t k = 0;
  std::vector<double> seconds;  ///< generate(), one per round
  std::vector<double> decode;   ///< generate() minus its prompt passes, one per round
  /// Greedy: of one run, as every round's are the same. Sampled: pooled over
  /// every round.
  SpeculativeStats stats;
  bool matches_plain = true;
};

/// Adds the counters of `from` to those of `into`.
void accumulate(SpeculativeStats& into, const SpeculativeStats& from) {
  into.steps += from.steps;
  into.target_passes += from.target_passes;
  into.draft_passes += from.draft_passes;
  into.generated += from.generated;
  into.proposed += from.proposed;
  into.accepted += from.accepted;
  const auto add = [](std::vector<std::int64_t>& a, const std::vector<std::int64_t>& b) {
    if (a.size() < b.size()) a.resize(b.size(), 0);
    for (std::size_t i = 0; i < b.size(); ++i) a[i] += b[i];
  };
  add(into.accepted_per_step, from.accepted_per_step);
  add(into.tested_at, from.tested_at);
  add(into.accepted_at, from.accepted_at);
}

/// Seconds for a prefill of `prompt` from an empty cache.
double prefill_seconds(Model& model, std::span<const std::int32_t> prompt) {
  const Clock::time_point t0 = Clock::now();
  model.reset();
  model.forward(prompt, 0);
  return seconds_since(t0);
}

double min_of(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }

double median_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 == 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/// Seconds per forward_all() of the first m tokens of `context` after the
/// rest of it, every pass at the same positions (each one rewinds the last):
/// a verification pass of m - 1 drafts, or a decode pass for m = 1. The mean
/// of `passes` passes.
double pass_seconds(Model& model, std::span<const std::int32_t> context, std::int64_t m,
                    int passes) {
  const auto n = static_cast<std::int64_t>(context.size());
  model.reset();
  model.forward(context, 0);
  const std::span<const std::int32_t> tokens = context.first(static_cast<std::size_t>(m));
  model.forward_all(tokens, n);  // first touch of this pass's scratch
  const Clock::time_point t0 = Clock::now();
  for (int p = 0; p < passes; ++p) model.forward_all(tokens, n);
  return seconds_since(t0) / passes;
}

int run(const Options& opt) {
  set_num_threads(opt.threads);
  const Tokenizer tokenizer = Tokenizer::from_dir(opt.model_dir);
  std::vector<std::pair<Prompt, std::vector<std::int32_t>>> prompts;
  // The pass costs are measured at the code prompt's context, whichever
  // prompts are timed, so that they compare across runs.
  const std::vector<std::int32_t> context = tokenizer.encode(kCopyHeavy.text);
  auto longest = static_cast<std::int64_t>(context.size());
  for (const std::string& name : opt.prompts) {
    for (const Prompt& p : kPrompts) {
      if (name != p.name) continue;
      prompts.emplace_back(p, tokenizer.encode(p.text));
      longest = std::max(longest, static_cast<std::int64_t>(prompts.back().second.size()));
    }
  }
  const std::int64_t max_seq = longest + opt.tokens;

  // The target first, alone, so that its peak RSS is its own.
  const ModelConfig cfg = ModelConfig::from_json_file(opt.model_dir / "config.json");
  Weights weights = load_checkpoint(opt.model_dir);
  // The draft's weights are a copy of the F32 handles, quantized: the
  // target keeps the F32 (or BF16) storage, the draft gets its own Q8_0.
  std::optional<Weights> draft_weights;
  if (wants(opt, "q8_0")) draft_weights.emplace(weights);
  if (opt.target_dtype == DType::BF16) convert_weights_bf16(weights, cfg);
  const std::size_t target_weight_bytes = weights.bytes();
  Model target(cfg, std::move(weights), max_seq);
  SamplingParams sampling;
  sampling.temperature = opt.temperature;
  Sampler warm_up(sampling);
  plain_generate(target, warm_up, prompts[0].second, opt.tokens);
  const double rss_target = peak_rss_mib();

  std::optional<Model> draft_model;
  std::size_t draft_weight_bytes = 0;
  if (draft_weights) {
    quantize_weights_q8_0(*draft_weights, cfg);
    draft_weight_bytes = draft_weights->bytes();
    draft_model.emplace(cfg, std::move(*draft_weights), max_seq);
    draft_weights.reset();
  }
  const char* target_name = opt.target_dtype == DType::BF16 ? "bf16" : "f32";

  std::printf("minillm_bench_spec: %s target%s, %d thread(s), %lld tokens per run, %d round(s), "
              "%s\n",
              target_name, draft_model ? ", q8_0 draft" : "", opt.threads,
              static_cast<long long>(opt.tokens), opt.rounds,
              opt.temperature > 0.0f ? strprintf("temperature %g", opt.temperature).c_str()
                                     : "greedy");
  if (kBuildProblem) {
    std::printf("\n*** NOT A RELEASE BUILD (%s): these numbers are meaningless. ***\n",
                kBuildProblem);
  }
  Report report(opt.threads, target_name, opt.temperature);

  // Pass costs at the code prompt's context, relative to the target's decode
  // pass: v(m) for every verification length a step can use, and c, the
  // draft's decode pass. Each is the fastest of opt.rounds interleaved
  // measurements, and v(1) = 1.
  const std::int64_t max_k = *std::max_element(opt.ks.begin(), opt.ks.end());
  std::vector<std::vector<double>> pass_s(static_cast<std::size_t>(max_k + 2));
  std::vector<double> draft_s;
  for (int r = 0; r < opt.rounds; ++r) {
    for (std::int64_t m = 1; m <= max_k + 1; ++m) {
      pass_s[static_cast<std::size_t>(m)].push_back(pass_seconds(target, context, m, 8));
    }
    if (draft_model) draft_s.push_back(pass_seconds(*draft_model, context, 1, 8));
  }
  const double decode_pass = min_of(pass_s[1]);
  /// v(m), the cost of a verification pass of m tokens in decode passes.
  std::vector<double> verify_cost(static_cast<std::size_t>(max_k + 2), 1.0);
  std::printf("\npass cost, in %s target decode passes (%.2f ms at a %zu-token context):\n",
              target_name, decode_pass * 1e3, context.size());
  std::string row = "  forward_all of m tokens:";
  for (std::int64_t m = 2; m <= max_k + 1; ++m) {
    const double v = min_of(pass_s[static_cast<std::size_t>(m)]) / decode_pass;
    verify_cost[static_cast<std::size_t>(m)] = v;
    row += strprintf("  m=%lld %.2f", static_cast<long long>(m), v);
    report.add_value("spec.verify_cost.m" + std::to_string(m), v, "x", opt.rounds);
  }
  std::printf("%s\n", row.c_str());
  double draft_cost = 0.0;
  if (draft_model) {
    draft_cost = min_of(draft_s) / decode_pass;
    std::printf("  q8_0 draft decode pass:  c = %.3f\n", draft_cost);
    report.add_value("spec.draft_cost.q8_0", draft_cost, "x", opt.rounds);
  }

  NgramDraft ngram;
  const bool sampled = opt.temperature > 0.0f;
  // Round r's sampling params, the same for every contender in the round.
  // Sampled, every round draws with a seed of its own: the base seed for the
  // warm-up (r = -1), then base + 1, base + 2, ...
  const auto round_sampling = [&](int r) {
    SamplingParams params = sampling;
    if (sampled) params.seed = sampling.seed + static_cast<std::uint64_t>(r + 1);
    return params;
  };
  // A contender's typical time: the fastest round for greedy runs, where
  // every round does the same work; the median round for sampled ones.
  const auto typical = [&](const std::vector<double>& v) {
    return sampled ? median_of(v) : min_of(v);
  };
  // Plain time over speculative time: of the typical rounds for greedy
  // runs; for sampled ones the median of the per-round ratios, each taken
  // between runs that drew with the same seed.
  const auto speedup = [&](const std::vector<double>& plain, const std::vector<double>& spec) {
    if (!sampled) return min_of(plain) / min_of(spec);
    std::vector<double> ratios;
    for (std::size_t r = 0; r < plain.size(); ++r) ratios.push_back(plain[r] / spec[r]);
    return median_of(ratios);
  };

  for (const auto& [prompt, ids] : prompts) {
    // Contenders: plain, then each drafter at each k.
    std::vector<Speculative> spec;
    for (const char* drafter : {"q8_0", "ngram"}) {
      if (!wants(opt, drafter) || (std::string_view(drafter) == "q8_0" && !draft_model)) continue;
      for (const std::int64_t k : opt.ks) {
        Speculative s;
        s.drafter = drafter;
        s.k = k;
        spec.push_back(std::move(s));
      }
    }

    // Round -1 warms up plain decoding and the first contender of each
    // drafter: every contender shares the target, the draft model and its
    // scratch, so one warm-up each covers the first touch of all of it.
    const std::span<const std::int32_t> all_but_last = std::span(ids).first(ids.size() - 1);
    std::vector<double> plain_seconds;
    std::vector<double> plain_decode;
    std::vector<std::int32_t> plain_ids;
    for (int r = -1; r < opt.rounds; ++r) {
      const SamplingParams params = round_sampling(r);
      // The prompt passes a speculative run makes, timed on their own: the
      // target's prefill of all but the last prompt token, and the draft
      // model's of the whole prompt. The decoders reset both before use.
      const double target_prefill = prefill_seconds(target, all_but_last);
      const double draft_prefill = draft_model ? prefill_seconds(*draft_model, ids) : 0.0;

      Sampler plain_sampler(params);
      double prefill = 0.0;
      Clock::time_point t0 = Clock::now();
      plain_ids = plain_generate(target, plain_sampler, ids, opt.tokens, &prefill);
      if (r >= 0) {
        plain_seconds.push_back(seconds_since(t0));
        plain_decode.push_back(plain_seconds.back() - prefill);
      }
      // A decoder of its own for every run, made before its clock starts: a
      // decoder's seed is fixed at construction, and sampled rounds each need
      // their own. The drafter is reset before every run, so the draft model
      // prefills the prompt again in every run, as the target does, and
      // draws from the round's seed.
      std::optional<DraftModel> q8_0_draft;
      if (draft_model) q8_0_draft.emplace(*draft_model, params);
      for (std::size_t i = 0; i < spec.size(); ++i) {
        Speculative& s = spec[i];
        if (r < 0 && i > 0 && spec[i - 1].drafter == s.drafter) continue;
        DraftSource& source = s.drafter == "q8_0" ? static_cast<DraftSource&>(*q8_0_draft)
                                                  : static_cast<DraftSource&>(ngram);
        SpeculativeDecoder decoder(target, source, params, SpeculativeParams{s.k});
        source.reset();
        t0 = Clock::now();
        const SpeculativeGeneration gen = decoder.generate(ids, opt.tokens, -1);
        if (r < 0) continue;
        s.seconds.push_back(seconds_since(t0));
        s.decode.push_back(s.seconds.back() - target_prefill -
                           (s.drafter == "q8_0" ? draft_prefill : 0.0));
        // Greedy rounds are identical: one round's counters say it all.
        if (sampled || r == 0) accumulate(s.stats, decoder.stats());
        if (!sampled && gen.ids != plain_ids) s.matches_plain = false;
      }
    }

    const auto tok_s = [&](double seconds) { return static_cast<double>(opt.tokens) / seconds; };
    std::printf("\n== %s prompt (%zu tokens), %lld new tokens, %s ==\n\n", prompt.name, ids.size(),
                static_cast<long long>(opt.tokens),
                sampled ? strprintf("median of %d rounds, seeds %llu to %llu", opt.rounds,
                                    static_cast<unsigned long long>(sampling.seed + 1),
                                    static_cast<unsigned long long>(sampling.seed + opt.rounds))
                              .c_str()
                        : strprintf("fastest of %d rounds", opt.rounds).c_str());
    std::printf("%-12s %9s %9s %8s %8s %9s %12s %10s  %s\n", "", "tok/s", "end2end", "decode",
                "accept", "tok/pass", "drafts/step", "predicted", "ids");
    std::printf("%-12s %9.1f %8.2fx %7.2fx\n", "plain", tok_s(typical(plain_seconds)), 1.0, 1.0);
    const std::string suffix = std::string(".") + prompt.name;
    report.add_value("spec.tok_s.plain" + suffix, tok_s(typical(plain_seconds)), "tok/s",
                     opt.rounds);

    for (const Speculative& s : spec) {
      const double end_to_end = speedup(plain_seconds, s.seconds);
      // A difference of two timings: in a run too short or too noisy for
      // the prompt passes to be a small part of it, it can come out <= 0,
      // and then there is no decode-only figure.
      const bool have_decode = min_of(plain_decode) > 0.0 && min_of(s.decode) > 0.0;
      const double decode_speedup = have_decode ? speedup(plain_decode, s.decode) : 0.0;
      const std::string decode = have_decode ? strprintf("%7.2fx", decode_speedup) : "      -";
      const SpeculativeStats& st = s.stats;
      const double steps = static_cast<double>(std::max<std::int64_t>(st.steps, 1));
      const double drafts_per_step = static_cast<double>(st.draft_passes) / steps;
      // A step costs a verification pass of its mean length, v(m), plus its
      // draft passes at c each (design §2.5, with v measured instead of
      // taken as 1); plain decoding pays one decode pass per token.
      const double c = s.drafter == "q8_0" ? draft_cost : 0.0;
      const double mean_m = 1.0 + static_cast<double>(st.proposed) / steps;
      const auto m = static_cast<std::size_t>(
          std::clamp<long long>(std::llround(mean_m), 1, static_cast<long long>(max_k + 1)));
      const double predicted = st.tokens_per_step() / (verify_cost[m] + drafts_per_step * c);
      const std::string label = s.drafter + " k=" + std::to_string(s.k);
      std::printf("%-12s %9.1f %8.2fx %s %8.3f %9.2f %12.2f %9.2fx  %s\n", label.c_str(),
                  tok_s(typical(s.seconds)), end_to_end, decode.c_str(), st.acceptance_rate(),
                  st.tokens_per_step(), drafts_per_step, predicted,
                  opt.temperature > 0.0f ? "-" : (s.matches_plain ? "= plain" : "DIFFER"));
      const std::string name = s.drafter + ".k" + std::to_string(s.k) + suffix;
      report.add_value("spec.speedup." + name, end_to_end, "x", opt.rounds);
      if (have_decode) {
        report.add_value("spec.decode_speedup." + name, decode_speedup, "x", opt.rounds);
      }
      report.add_value("spec.predicted_speedup." + name, predicted, "x", 1);
      report.add_value("spec.acceptance." + name, st.acceptance_rate(), "ratio", st.proposed);
      report.add_value("spec.tokens_per_pass." + name, st.tokens_per_step(), "tokens", st.steps);
      std::string depth = "    acceptance by depth:";
      for (std::size_t i = 0; i < st.tested_at.size(); ++i) {
        if (st.tested_at[i] == 0) break;
        depth += strprintf(" %.2f", static_cast<double>(st.accepted_at[i]) /
                                        static_cast<double>(st.tested_at[i]));
      }
      if (s.k > 1) std::printf("%s\n", depth.c_str());
    }
    std::fflush(stdout);
  }

  const double rss_all = peak_rss_mib();
  constexpr double kMiB = 1024.0 * 1024.0;
  const double target_kv = static_cast<double>(target.kv_cache().bytes()) / kMiB;
  std::printf("\nmemory (KV caches sized for %lld positions):\n", static_cast<long long>(max_seq));
  std::printf("  %s target: weights %.1f MiB, KV cache %.1f MiB\n", target_name,
              static_cast<double>(target_weight_bytes) / kMiB, target_kv);
  report.add_value(std::string("memory.weights.target_") + target_name,
                   static_cast<double>(target_weight_bytes) / kMiB, "MiB");
  report.add_value("memory.kv.target", target_kv, "MiB");
  if (draft_model) {
    const double draft_kv = static_cast<double>(draft_model->kv_cache().bytes()) / kMiB;
    std::printf("  q8_0 draft: weights %.1f MiB, KV cache %.1f MiB (+%.0f%% of the target's)\n",
                static_cast<double>(draft_weight_bytes) / kMiB, draft_kv,
                100.0 * (static_cast<double>(draft_weight_bytes) / kMiB + draft_kv) /
                    (static_cast<double>(target_weight_bytes) / kMiB + target_kv));
    report.add_value("memory.weights.draft_q8_0", static_cast<double>(draft_weight_bytes) / kMiB,
                     "MiB");
    report.add_value("memory.kv.draft_q8_0", draft_kv, "MiB");
  }
  std::printf("  peak RSS: %.1f MiB with the target alone, %.1f MiB with everything\n",
              rss_target, rss_all);
  report.add_value(std::string("memory.peak_rss.target_") + target_name, rss_target, "MiB");
  report.add_value("memory.peak_rss.with_drafts", rss_all, "MiB");
  std::printf("\n");
  report.print_machine_lines();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  try {
    if (const std::optional<int> status = parse_options(argc, argv, opt)) return *status;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "minillm_bench_spec: %s\n", e.what());
    return kExitError;
  }

  if (kBuildProblem && !opt.allow_debug_build) {
    std::fprintf(stderr,
                 "minillm_bench_spec: refusing to run: this binary was %s, and its numbers would "
                 "be meaningless.\nBuild the release preset instead "
                 "(--allow-debug-build runs anyway, to smoke-test the benchmark itself).\n",
                 kBuildProblem);
    return kExitError;
  }

  std::error_code ec;
  if (!fs::is_regular_file(opt.model_dir / "config.json", ec)) {
    std::fprintf(stderr,
                 "minillm_bench_spec: no model at '%s' (looked for config.json).\n"
                 "Run `python oracle/generate.py` from the repository root to download it, or "
                 "pass --model-dir.\n",
                 opt.model_dir.string().c_str());
    return kExitNoModel;
  }

  try {
    return run(opt);
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "minillm_bench_spec: %s\n", e.what());
    return kExitError;
  }
}
