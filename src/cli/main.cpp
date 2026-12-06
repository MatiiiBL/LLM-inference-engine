// The `minillm` executable — owned by workflow 09-cli.
//
// Load a model, tokenize a prompt, generate, print. The continuation is
// streamed to stdout as it is generated, followed by one newline, and nothing
// else is ever written there: the banner, timings and --print-ids all go to
// stderr, so `minillm ... > out.txt` captures exactly the generated text.
//
// Exit status: 0 on success (and for --help), 2 for a malformed command line,
// 1 for anything that goes wrong after parsing. No exception escapes main().
//
// The pieces live in private headers next to this file so the test can reach
// them: args.h (flags, usage, the model-directory check), utf8_stream.h and
// generate.h (the prefill/decode loop). With --draft, SpeculativeDecoder
// (minillm/speculative.h) replaces generate.h's loop, with the same stopping
// rules and the same streaming.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "args.h"
#include "generate.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/runtime.h"
#include "minillm/sampler.h"
#include "minillm/speculative.h"
#include "minillm/tokenizer.h"
#include "utf8_stream.h"

namespace {

using Clock = std::chrono::steady_clock;

double seconds_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

void write_stdout(const std::string& bytes) {
  if (bytes.empty()) return;
  std::fwrite(bytes.data(), 1, bytes.size(), stdout);
  std::fflush(stdout);
}

void print_ids(const char* label, std::span<const std::int32_t> ids) {
  std::fprintf(stderr, "%s:", label);
  for (const std::int32_t id : ids) std::fprintf(stderr, " %d", id);
  std::fprintf(stderr, "\n");
}

/// The weight format the model runs with, and for --weights auto, why: the
/// banner's " (auto: ...)".
struct WeightChoice {
  minillm::DType format;
  std::string why;
};

/// Converts the loaded F32 weights to the format --weights asks for. Unset
/// (auto) tries bf16 and keeps f32 if any weight is not exact in bf16, which
/// convert_weights_bf16 reports by throwing before it replaces anything.
WeightChoice choose_weights(std::optional<minillm::DType> requested, minillm::Weights& weights,
                            const minillm::ModelConfig& cfg) {
  using namespace minillm;
  if (!requested) {
    try {
      convert_weights_bf16(weights, cfg);
      return {DType::BF16, " (auto: exact in bf16)"};
    } catch (const std::invalid_argument& e) {
      std::string_view reason = e.what();
      if (reason.starts_with("convert_weights_bf16: ")) {
        reason.remove_prefix(std::string_view("convert_weights_bf16: ").size());
      }
      return {DType::F32, " (auto: " + std::string(reason) + ")"};
    } catch (const std::runtime_error&) {
      // A missing tensor. Left f32, the Model constructor reports it as it
      // would have without auto, with the shape it expects.
      return {DType::F32, ""};
    }
  }
  if (*requested == DType::BF16) {
    try {
      convert_weights_bf16(weights, cfg);
    } catch (const std::invalid_argument& e) {
      throw std::runtime_error(std::string("--weights bf16: ") + e.what() +
                               "; --weights f32 or auto keeps the weights as stored");
    }
  }
  if (*requested == DType::Q8_0) quantize_weights_q8_0(weights, cfg);
  return {*requested, ""};
}

int run(const minillm::cli::Options& opts) {
  using namespace minillm;

  // Cheap checks first, so a typo never waits on a 500 MB weight load.
  cli::check_model_dir(opts.model_dir);
  opts.sampling.validate();
  // The kernels in minillm::ops share one process-wide pool; this sizes it.
  // Every op's output is bitwise the same at any thread count.
  set_num_threads(opts.threads);

  const Clock::time_point t_load = Clock::now();
  ModelConfig cfg = ModelConfig::from_json_file(opts.model_dir / "config.json");
  const Tokenizer tokenizer = Tokenizer::from_dir(opts.model_dir);
  const std::vector<std::int32_t> prompt_ids = tokenizer.encode(opts.prompt);

  const auto n_prompt = static_cast<std::int64_t>(prompt_ids.size());
  if (opts.max_tokens > cfg.max_position_embeddings - n_prompt) {
    throw std::runtime_error("the prompt (" + std::to_string(n_prompt) + " tokens) plus " +
                             "--max-tokens " + std::to_string(opts.max_tokens) +
                             " exceeds the model's context of " +
                             std::to_string(cfg.max_position_embeddings) + " tokens");
  }
  // config.json is what transformers' generate() stops on; tokenizer_config.json
  // is only a fallback for checkpoints whose config does not name one.
  const std::int32_t eos_id =
      opts.ignore_eos ? -1 : (cfg.eos_token_id >= 0 ? cfg.eos_token_id : tokenizer.eos_id());

  Weights weights = load_checkpoint(opts.model_dir);
  // --draft q8_0's model: a copy of the tensor handles, quantized before the
  // model's own weights are converted, so the two never both hold a
  // converted copy of the F32 storage they share.
  std::optional<Model> draft_model;
  std::size_t draft_bytes = 0;
  if (opts.draft == cli::Draft::kQ8_0) {
    Weights draft_weights = weights;
    quantize_weights_q8_0(draft_weights, cfg);
    draft_bytes = draft_weights.bytes();
    draft_model.emplace(cfg, std::move(draft_weights), n_prompt + opts.max_tokens,
                        opts.kv_cache);
  }
  // Each tensor's F32 storage is freed as soon as its BF16 or Q8_0 copy
  // replaces it, so the weights never take more than the F32 checkpoint plus
  // one converted tensor.
  const auto [format, why] = choose_weights(opts.weights, weights, cfg);
  const std::size_t weight_bytes = weights.bytes();
  Model model(std::move(cfg), std::move(weights), n_prompt + opts.max_tokens, opts.kv_cache);
  const ModelConfig& mc = model.config();
  // Calls too small to gain from the efficiency cores use at most the
  // performance cores' threads, which is ThreadPool's default size.
  const int threads = num_threads();
  const int fast = ThreadPool().size();
  const std::string thread_count =
      fast < threads && fast < static_cast<int>(std::thread::hardware_concurrency())
          ? "up to " + std::to_string(threads) + " threads, " + std::to_string(fast) +
                " for small calls"
          : std::to_string(threads) + " thread(s)";
  std::fprintf(stderr,
               "minillm: loaded %s (%s, %lld layers, hidden %lld, vocab %lld) in %.2f s; "
               "%s weights%s, %.1f MB; %s; %s KV cache, %.1f MB\n",
               opts.model_dir.string().c_str(), mc.model_type.c_str(),
               static_cast<long long>(mc.num_hidden_layers),
               static_cast<long long>(mc.hidden_size), static_cast<long long>(mc.vocab_size),
               seconds_between(t_load, Clock::now()), dtype_name(format), why.c_str(),
               static_cast<double>(weight_bytes) / 1e6, thread_count.c_str(),
               dtype_name(model.kv_cache().dtype()),
               static_cast<double>(model.kv_cache().bytes()) / 1e6);
  // The drafter, if any, and the decoder over it.
  std::optional<DraftModel> q8_0_draft;
  std::optional<NgramDraft> ngram_draft;
  std::optional<SpeculativeDecoder> decoder;
  if (opts.draft != cli::Draft::kNone) {
    DraftSource* source = nullptr;
    if (draft_model) {
      source = &q8_0_draft.emplace(*draft_model, opts.sampling);
    } else {
      source = &ngram_draft.emplace(opts.ngram);
    }
    decoder.emplace(model, *source, opts.sampling, SpeculativeParams{opts.num_draft});
    std::fprintf(stderr, "minillm: speculative decoding: up to %lld draft tokens per step, ",
                 static_cast<long long>(opts.num_draft));
    if (draft_model) {
      std::fprintf(stderr, "from a q8_0 copy of the model, %.1f MB\n",
                   static_cast<double>(draft_bytes) / 1e6);
    } else {
      std::fprintf(stderr, "from n-gram prompt lookup, n-grams of %lld tokens down to 1\n",
                   static_cast<long long>(opts.ngram));
    }
  }
  if (opts.print_ids) print_ids("prompt ids", prompt_ids);

  Sampler sampler(opts.sampling);
  cli::Utf8Stream stream;
  const Clock::time_point t_start = Clock::now();
  Clock::time_point t_first = t_start;
  bool first = true;
  const auto on_token = [&](std::int32_t id) {
    if (first) {
      t_first = Clock::now();
      first = false;
    }
    write_stdout(stream.push(tokenizer.decode_token(id)));
  };

  cli::Generation gen;
  if (decoder) {
    SpeculativeGeneration spec = decoder->generate(prompt_ids, opts.max_tokens, eos_id, on_token);
    gen.ids = std::move(spec.ids);
    gen.stop = spec.stopped_at_eos ? cli::StopReason::kEos : cli::StopReason::kMaxTokens;
  } else {
    gen = cli::generate(model, sampler, prompt_ids, opts.max_tokens, eos_id,
                        opts.sampling.repetition_penalty != 1.0f, on_token);
  }
  write_stdout(stream.finish() + "\n");
  const Clock::time_point t_end = Clock::now();

  const auto n_gen = static_cast<long long>(gen.ids.size());
  std::fprintf(stderr, "minillm: stopped at %s after %lld tokens; prompt %lld tokens",
               gen.stop == cli::StopReason::kEos ? "eos" : "max-tokens", n_gen,
               static_cast<long long>(n_prompt));
  if (n_gen > 0) {
    std::fprintf(stderr, ", first token after %.2f s", seconds_between(t_start, t_first));
  }
  if (n_gen > 1) {
    std::fprintf(stderr, ", %.1f tok/s after that",
                 static_cast<double>(n_gen - 1) / seconds_between(t_first, t_end));
  }
  std::fprintf(stderr, "\n");
  if (decoder) {
    const SpeculativeStats& st = decoder->stats();
    std::fprintf(stderr,
                 "minillm: speculative decoding: %lld of %lld draft tokens accepted (%.1f%%), "
                 "%.2f tokens per verification pass, %lld target passes, %lld draft passes\n",
                 static_cast<long long>(st.accepted), static_cast<long long>(st.proposed),
                 100.0 * st.acceptance_rate(), st.tokens_per_step(),
                 static_cast<long long>(st.target_passes), static_cast<long long>(st.draft_passes));
  }
  if (opts.print_ids) print_ids("generated ids", gen.ids);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    minillm::cli::Options opts;
    try {
      opts = minillm::cli::parse_args(args);
    } catch (const minillm::cli::UsageError& e) {
      std::fprintf(stderr, "minillm: %s\nRun 'minillm --help' for usage.\n", e.what());
      return 2;
    }
    if (opts.help) {
      std::fwrite(minillm::cli::kUsage.data(), 1, minillm::cli::kUsage.size(), stdout);
      return 0;
    }
    return run(opts);
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "minillm: error: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fflush(stdout);
    std::fprintf(stderr, "minillm: error: unknown exception\n");
    return 1;
  }
}
