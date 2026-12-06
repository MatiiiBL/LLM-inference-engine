// Command-line parsing for the `minillm` executable.
//
// Private to src/cli/. Header-only because src/cli/main.cpp is the only source
// file the minillm target compiles, and tests/cli/test_cli.cpp includes this
// header directly so the parser can be tested without spawning a process.

#ifndef MINILLM_SRC_CLI_ARGS_H
#define MINILLM_SRC_CLI_ARGS_H

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>

#include "minillm/model.h"
#include "minillm/sampler.h"
#include "minillm/tensor.h"

namespace minillm::cli {

/// Where --draft takes speculative decoding's draft tokens from, if anywhere.
enum class Draft {
  kNone,   ///< plain decoding, one target pass per token
  kQ8_0,   ///< DraftModel over a Q8_0 copy of the model
  kNgram,  ///< NgramDraft: prompt lookup
};

/// --num-draft's range: one verification pass scores the drafts and one more
/// position.
inline constexpr std::int64_t kMaxNumDraft = Model::kMaxForwardAllTokens - 1;

/// Everything the command line controls. The defaults are the documented ones;
/// SamplingParams' own defaults (greedy, seed 42) already match them.
struct Options {
  std::filesystem::path model_dir;
  std::string prompt;
  std::int64_t max_tokens = 64;
  SamplingParams sampling;
  int threads = 0;
  /// F32, BF16 (convert_weights_bf16 at load) or Q8_0 (quantize_weights_q8_0);
  /// unset is --weights auto: BF16 where that is lossless, F32 otherwise.
  std::optional<DType> weights;
  /// What the KV cache stores keys and values as: F32 (exact) or BF16
  /// (opt-in, lossy). Model's kv_dtype, for the model and a --draft q8_0 copy.
  DType kv_cache = DType::F32;
  Draft draft = Draft::kNone;
  /// SpeculativeParams::num_draft; only read with a draft.
  std::int64_t num_draft = 4;
  /// NgramDraft's max_ngram; only read with --draft ngram.
  std::int64_t ngram = 3;
  bool ignore_eos = false;
  bool print_ids = false;
  bool help = false;
};

/// A malformed command line. The message names the offending flag.
class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Keep in sync with parse_args() below; the test checks that every flag listed
// here is one the parser accepts, and the other way round.
inline constexpr std::string_view kUsage =
    "usage: minillm --model <dir> --prompt <text> [options]\n"
    "\n"
    "  --model <dir>              config.json, tokenizer.json, model.safetensors\n"
    "  --prompt <text>            prompt to complete\n"
    "  --max-tokens <n>           tokens to generate       (default 64)\n"
    "  --temperature <f>          0 means greedy           (default 0)\n"
    "  --top-k <n>                0 disables               (default 0)\n"
    "  --top-p <f>                1 disables               (default 1)\n"
    "  --repetition-penalty <f>                            (default 1)\n"
    "  --seed <n>                                          (default 42)\n"
    "  --threads <n>              threads to use, 0 = auto (default 0)\n"
    "  --weights <format>         auto, f32, bf16 or q8_0  (default auto)\n"
    "  --kv-cache <format>        f32 or bf16              (default f32)\n"
    "  --draft <source>           none, q8_0 or ngram      (default none)\n"
    "  --num-draft <n>            draft tokens per step    (default 4)\n"
    "  --ngram <n>                longest n-gram looked up (default 3)\n"
    "  --ignore-eos               keep generating past the end-of-text token\n"
    "  --print-ids                print prompt and generated token ids to stderr\n"
    "  --help\n"
    "\n"
    "The continuation is streamed to stdout; everything else goes to stderr.\n"
    "Any flag that takes a value also accepts --flag=value.\n"
    "--threads 0 uses one thread per hardware thread. Where cores differ (Apple\n"
    "silicon), only work big enough to gain from the efficiency cores, such as a\n"
    "long prompt, uses more threads than the performance cores have. The output\n"
    "is the same at any --threads; only the speed changes.\n"
    "--weights auto stores the projections and the embedding in bf16 (269 MB\n"
    "instead of 538 MB for SmolLM2-135M) when bf16 holds every value exactly, as\n"
    "for a bf16 checkpoint, and in f32 otherwise, so no weight ever changes.\n"
    "--weights bf16 insists on bf16, and fails where it would round a value.\n"
    "--weights q8_0 rounds the projections and the embedding to 8 bits at load\n"
    "(143 MB instead of 538 MB for SmolLM2-135M); arithmetic stays f32.\n"
    "--kv-cache bf16 stores the keys and values in bf16, half the memory of f32\n"
    "(23 KB instead of 46 KB per position for SmolLM2-135M). Unlike --weights\n"
    "bf16 it rounds every key and value, so the output can differ from f32's;\n"
    "arithmetic stays f32. It applies to a --draft q8_0 copy too.\n"
    "--draft turns on speculative decoding: a drafter proposes --num-draft\n"
    "tokens (1 to 31), and one pass of the model checks them all and keeps\n"
    "those it would have chosen itself. Greedy output is plain decoding's, but\n"
    "for near-ties in the logits; sampled output has the same distribution,\n"
    "though not the same ids for a seed. --draft q8_0 drafts with a q8_0 copy\n"
    "of the model, and pays off only where its passes cost much less than the\n"
    "model's (f32 weights, few threads). --draft ngram copies what followed\n"
    "the context's last few tokens earlier in it: free, and good on text that\n"
    "repeats itself, such as code. --ngram n looks up the last n tokens first,\n"
    "then n - 1, and so on down to one.\n";

namespace detail {

/// Parses all of `text` as a float, accepting what std::from_chars does: an
/// optional '-', then decimal digits with an optional fraction and exponent.
/// std::from_chars itself has no float overload in the libc++ that Xcode 16
/// ships, so this goes through strtof, after rejecting the extra syntax strtof
/// would take: leading whitespace, a leading '+', hex floats, inf and nan.
inline bool parse_float(std::string_view text, float& value) {
  if (text.empty() || text.front() == '+') return false;
  if (text.find_first_not_of("0123456789.eE+-") != std::string_view::npos) return false;
  const std::string s(text);
  char* end = nullptr;
  errno = 0;
  value = std::strtof(s.c_str(), &end);
  return end == s.c_str() + s.size() && errno != ERANGE;
}

/// Parses all of `text` as a T and checks it with `ok`. Anything else — junk,
/// trailing characters, overflow, NaN or infinity, a value `ok` rejects — is
/// a UsageError of the form "--flag must be <requirement>, got '<text>'".
template <class T, class Pred>
T parse_number(std::string_view flag, std::string_view text, std::string_view requirement,
               Pred ok) {
  T value{};
  bool valid = false;
  if constexpr (std::is_floating_point_v<T>) {
    static_assert(std::is_same_v<T, float>, "parse_float only handles float");
    valid = parse_float(text, value) && std::isfinite(value);
  } else {
    const char* first = text.data();
    const char* last = first + text.size();
    const auto [ptr, ec] = std::from_chars(first, last, value);
    valid = ec == std::errc{} && ptr == last;
  }
  if (!valid || !ok(value)) {
    throw UsageError(std::string(flag) + " must be " + std::string(requirement) + ", got '" +
                     std::string(text) + "'");
  }
  return value;
}

}  // namespace detail

/// Parses the arguments after argv[0]. Flags take their value either as the
/// next argument or as --flag=value; the next argument counts as missing if it
/// starts with "--", so a prompt that does must use the = form. A repeated
/// flag keeps its last value. --help (or -h) stops parsing and skips the
/// required-flag checks. Throws UsageError on anything malformed.
inline Options parse_args(std::span<const std::string_view> args) {
  Options opts;
  bool have_model = false;
  bool have_prompt = false;
  bool have_num_draft = false;
  bool have_ngram = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "-h") {
      opts.help = true;
      return opts;
    }
    if (!arg.starts_with("--")) {
      throw UsageError("unexpected argument '" + std::string(arg) + "'");
    }

    std::string_view flag = arg;
    std::optional<std::string_view> inline_value;
    if (const std::size_t eq = arg.find('='); eq != std::string_view::npos) {
      flag = arg.substr(0, eq);
      inline_value = arg.substr(eq + 1);
    }

    const auto no_value = [&] {
      if (inline_value) throw UsageError(std::string(flag) + " takes no value");
    };
    const auto value = [&]() -> std::string_view {
      if (inline_value) return *inline_value;
      if (i + 1 >= args.size() || args[i + 1].starts_with("--")) {
        throw UsageError(std::string(flag) + " needs a value");
      }
      return args[++i];
    };
    const auto non_negative = [](auto v) { return v >= 0; };
    const auto positive = [](auto v) { return v > 0; };

    if (flag == "--help") {
      no_value();
      opts.help = true;
      return opts;
    } else if (flag == "--model") {
      opts.model_dir = value();
      have_model = true;
    } else if (flag == "--prompt") {
      opts.prompt = value();
      have_prompt = true;
    } else if (flag == "--max-tokens") {
      opts.max_tokens =
          detail::parse_number<std::int64_t>(flag, value(), "an integer >= 0", non_negative);
    } else if (flag == "--temperature") {
      opts.sampling.temperature =
          detail::parse_number<float>(flag, value(), "a number >= 0", non_negative);
    } else if (flag == "--top-k") {
      opts.sampling.top_k =
          detail::parse_number<std::int64_t>(flag, value(), "an integer >= 0", non_negative);
    } else if (flag == "--top-p") {
      opts.sampling.top_p = detail::parse_number<float>(
          flag, value(), "a number in (0, 1]", [](float v) { return v > 0.0f && v <= 1.0f; });
    } else if (flag == "--repetition-penalty") {
      opts.sampling.repetition_penalty =
          detail::parse_number<float>(flag, value(), "a number > 0", positive);
    } else if (flag == "--seed") {
      opts.sampling.seed = detail::parse_number<std::uint64_t>(
          flag, value(), "an integer >= 0", [](std::uint64_t) { return true; });
    } else if (flag == "--threads") {
      opts.threads = detail::parse_number<int>(flag, value(), "an integer >= 0", non_negative);
    } else if (flag == "--weights") {
      const std::string_view v = value();
      if (v == "auto") {
        opts.weights.reset();
      } else if (v == "f32") {
        opts.weights = DType::F32;
      } else if (v == "bf16") {
        opts.weights = DType::BF16;
      } else if (v == "q8_0") {
        opts.weights = DType::Q8_0;
      } else {
        throw UsageError("--weights must be auto, f32, bf16 or q8_0, got '" + std::string(v) +
                         "'");
      }
    } else if (flag == "--kv-cache") {
      const std::string_view v = value();
      if (v == "f32") {
        opts.kv_cache = DType::F32;
      } else if (v == "bf16") {
        opts.kv_cache = DType::BF16;
      } else {
        throw UsageError("--kv-cache must be f32 or bf16, got '" + std::string(v) + "'");
      }
    } else if (flag == "--draft") {
      const std::string_view v = value();
      if (v == "none") {
        opts.draft = Draft::kNone;
      } else if (v == "q8_0") {
        opts.draft = Draft::kQ8_0;
      } else if (v == "ngram") {
        opts.draft = Draft::kNgram;
      } else {
        throw UsageError("--draft must be none, q8_0 or ngram, got '" + std::string(v) + "'");
      }
    } else if (flag == "--num-draft") {
      opts.num_draft = detail::parse_number<std::int64_t>(
          flag, value(), "an integer in [1, " + std::to_string(kMaxNumDraft) + "]",
          [](std::int64_t v) { return v >= 1 && v <= kMaxNumDraft; });
      have_num_draft = true;
    } else if (flag == "--ngram") {
      opts.ngram = detail::parse_number<std::int64_t>(flag, value(), "an integer >= 1", positive);
      have_ngram = true;
    } else if (flag == "--ignore-eos") {
      no_value();
      opts.ignore_eos = true;
    } else if (flag == "--print-ids") {
      no_value();
      opts.print_ids = true;
    } else {
      throw UsageError("unknown option '" + std::string(flag) + "'");
    }
  }

  if (!have_model) throw UsageError("missing required --model <dir>");
  if (opts.model_dir.empty()) throw UsageError("--model must not be empty");
  if (!have_prompt) throw UsageError("missing required --prompt <text>");
  if (opts.prompt.empty()) throw UsageError("--prompt must not be empty");
  if (have_num_draft && opts.draft == Draft::kNone) {
    throw UsageError("--num-draft needs --draft q8_0 or ngram");
  }
  if (have_ngram && opts.draft != Draft::kNgram) throw UsageError("--ngram needs --draft ngram");
  return opts;
}

/// Checks that `dir` holds the files a model needs before anything tries to
/// load it, so a typo or a half-copied checkpoint produces one readable line
/// rather than whichever loader error happens to trip first. Throws
/// std::runtime_error listing every missing file at once.
inline void check_model_dir(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const std::string where = "--model '" + dir.string() + "'";
  if (!fs::exists(dir, ec)) throw std::runtime_error(where + ": no such directory");
  if (!fs::is_directory(dir, ec)) throw std::runtime_error(where + ": not a directory");

  std::vector<std::string> missing;
  for (const char* name : {"config.json", "tokenizer.json"}) {
    if (!fs::is_regular_file(dir / name, ec)) missing.emplace_back(name);
  }
  // A sharded checkpoint has an index instead of model.safetensors; the
  // loader accepts either.
  if (!fs::is_regular_file(dir / "model.safetensors", ec) &&
      !fs::is_regular_file(dir / "model.safetensors.index.json", ec)) {
    missing.emplace_back("model.safetensors");
  }
  if (missing.empty()) return;

  std::string list;
  for (const std::string& name : missing) {
    if (!list.empty()) list += ", ";
    list += name;
  }
  throw std::runtime_error(where + " is not a model directory: missing " + list);
}

}  // namespace minillm::cli

#endif  // MINILLM_SRC_CLI_ARGS_H
