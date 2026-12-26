// `minillm-mpi`: greedy generation with the model split across MPI ranks.
//
//   mpirun -np 4 build/mpi/src/minillm-mpi --model DIR --prompt "The capital of France is"
//   mpirun -np 4 build/mpi/src/minillm-mpi --pp 2 ...   (2 stages of 2 TP ranks)
//
// Every rank loads the checkpoint, keeps its tensor-parallel shard and runs
// every forward pass; rank 0 alone streams the text to stdout and the
// timings to stderr. Greedy decoding needs no broadcast for correctness,
// since every rank holds bit-identical logits, but rank 0's choice is
// broadcast anyway so that the ranks cannot drift apart silently.
//
// An exception on any rank aborts the whole job (MPI_Abort): the others
// would otherwise wait forever in their next collective.

#include <mpi.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "../cli/args.h"
#include "../cli/utf8_stream.h"
#include "minillm/config.h"
#include "minillm/model.h"
#include "minillm/mpi_communicator.h"
#include "minillm/ops.h"
#include "minillm/runtime.h"
#include "minillm/tokenizer.h"

namespace {

constexpr std::string_view kUsage =
    "usage: mpirun -np N minillm-mpi --model DIR --prompt TEXT [options]\n"
    "\n"
    "Greedy generation across the N MPI ranks: tensor-parallel, or with --pp S\n"
    "a grid of S pipeline stages of N / S tensor-parallel ranks each.\n"
    "\n"
    "  --model DIR         model directory (config.json, model.safetensors, tokenizer.json)\n"
    "  --prompt TEXT       the prompt\n"
    "  --max-tokens N      tokens to generate (default 64)\n"
    "  --weights FORMAT    f32, bf16 or q8_0, or auto (default): bf16 where lossless\n"
    "  --threads N         kernel threads per rank (default 1)\n"
    "  --pp S              pipeline stages (default 1); S must divide N\n"
    "  --microbatches M    prefill micro-batches with --pp (default 1)\n"
    "  --print-ids         also print the prompt and generated ids (stderr)\n"
    "  --help              this text\n";

struct Options {
  std::filesystem::path model_dir;
  std::string prompt;
  std::int64_t max_tokens = 64;
  std::string weights = "auto";
  int threads = 1;
  int pp = 1;
  int microbatches = 1;
  bool print_ids = false;
  bool help = false;
};

Options parse(int argc, char** argv) {
  using minillm::cli::detail::parse_number;
  constexpr auto positive = [](auto v) { return v >= 1; };
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string_view a = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(std::string(a) + " needs a value");
      return argv[++i];
    };
    if (a == "--model") {
      o.model_dir = value();
    } else if (a == "--prompt") {
      o.prompt = value();
    } else if (a == "--max-tokens") {
      o.max_tokens = parse_number<std::int64_t>(a, value(), "an integer >= 1", positive);
    } else if (a == "--weights") {
      o.weights = value();
    } else if (a == "--threads") {
      o.threads = parse_number<int>(a, value(), "an integer >= 0", [](int v) { return v >= 0; });
    } else if (a == "--pp") {
      o.pp = parse_number<int>(a, value(), "an integer >= 1", positive);
    } else if (a == "--microbatches") {
      o.microbatches = parse_number<int>(a, value(), "an integer >= 1", positive);
    } else if (a == "--print-ids") {
      o.print_ids = true;
    } else if (a == "--help" || a == "-h") {
      o.help = true;
    } else {
      throw std::invalid_argument("unknown argument '" + std::string(a) + "'");
    }
  }
  if (o.help) return o;
  if (o.model_dir.empty() || o.prompt.empty()) throw std::invalid_argument("--model and --prompt are required");
  if (o.weights != "auto" && o.weights != "f32" && o.weights != "bf16" && o.weights != "q8_0") {
    throw std::invalid_argument("--weights must be auto, f32, bf16 or q8_0");
  }
  return o;
}

/// Loads this rank's shard. auto tries bf16 and falls back to f32 where bf16
/// would round a weight; each rank decides for its own shard, which is
/// sound because bf16 is only ever chosen where it changes no value.
minillm::Model load(const Options& o, std::int64_t max_seq, minillm::ParallelGroups comm,
                    std::string& format) {
  using minillm::DType;
  if (o.weights == "auto") {
    try {
      format = "bf16 (auto)";
      return minillm::Model::from_dir(o.model_dir, max_seq, DType::BF16, comm);
    } catch (const std::invalid_argument&) {
      format = "f32 (auto: bf16 would round)";
      return minillm::Model::from_dir(o.model_dir, max_seq, DType::F32, comm);
    }
  }
  format = o.weights;
  const DType dt = o.weights == "f32" ? DType::F32 : o.weights == "bf16" ? DType::BF16 : DType::Q8_0;
  return minillm::Model::from_dir(o.model_dir, max_seq, dt, comm);
}

void write_stdout(const std::string& bytes) {
  if (bytes.empty()) return;
  std::fwrite(bytes.data(), 1, bytes.size(), stdout);
  std::fflush(stdout);
}

int run(const Options& o, int rank) {
  using namespace minillm;
  set_num_threads(o.threads);
  MpiCommunicator comm;
  if (comm.size() % o.pp != 0) {
    throw std::invalid_argument("--pp " + std::to_string(o.pp) + " does not divide the " +
                                std::to_string(comm.size()) + " ranks");
  }
  const int tp = comm.size() / o.pp;
  const GridPosition at = grid_position(comm.rank(), tp, o.pp);
  MpiCommunicator tensor(at.stage, at.tp_rank);
  MpiCommunicator pipeline(at.tp_rank, at.stage);
  const ParallelGroups groups{tp > 1 ? &tensor : nullptr, o.pp > 1 ? &pipeline : nullptr};
  const bool root = rank == 0;

  const double t_load = mpi_wtime();
  const ModelConfig cfg = ModelConfig::from_json_file(o.model_dir / "config.json");
  const Tokenizer tokenizer = Tokenizer::from_dir(o.model_dir);
  const std::vector<std::int32_t> prompt = tokenizer.encode(o.prompt);
  const auto n_prompt = static_cast<std::int64_t>(prompt.size());
  if (n_prompt == 0) throw std::invalid_argument("the prompt encodes to no tokens");
  if (o.max_tokens > cfg.max_position_embeddings - n_prompt) {
    throw std::invalid_argument("the prompt plus --max-tokens exceeds the model's context");
  }
  std::string format;
  Model model = load(o, n_prompt + o.max_tokens, groups, format);
  model.set_pipeline_microbatches(o.microbatches);
  comm.barrier();
  const double loaded = mpi_wtime() - t_load;
  if (root) {
    const RankShard& s = model.shard();
    std::fprintf(stderr,
                 "minillm-mpi: %d ranks (%d stage(s) x %d TP) x %d thread(s); %s weights; loaded "
                 "in %.2f s; rank 0 holds layers [%lld, %lld), "
                 "query heads [%lld, %lld), KV heads [%lld, %lld), %lld of %lld MLP features, "
                 "%lld of %lld vocabulary rows\n",
                 comm.size(), o.pp, tp, num_threads(), format.c_str(), loaded,
                 static_cast<long long>(model.layers().begin),
                 static_cast<long long>(model.layers().end),
                 static_cast<long long>(s.q_heads.begin), static_cast<long long>(s.q_heads.end),
                 static_cast<long long>(s.kv_heads.begin), static_cast<long long>(s.kv_heads.end),
                 static_cast<long long>(s.ffn.size()), static_cast<long long>(cfg.intermediate_size),
                 static_cast<long long>(s.vocab.size()), static_cast<long long>(cfg.vocab_size));
  }

  const std::int32_t eos = cfg.eos_token_id >= 0 ? cfg.eos_token_id : tokenizer.eos_id();
  cli::Utf8Stream stream;
  std::vector<std::int32_t> generated;
  comm.reset_stats();
  tensor.reset_stats();
  pipeline.reset_stats();
  const double t0 = mpi_wtime();
  double t_first = t0;
  std::span<const float> logits = model.forward(prompt, 0);
  for (;;) {
    const Tensor row = Tensor::wrap(const_cast<float*>(logits.data()),
                                    Shape{static_cast<std::int64_t>(logits.size())});
    std::int32_t id = ops::argmax(row);
    comm.broadcast(&id, sizeof(id), 0);
    if (generated.empty()) t_first = mpi_wtime();
    if (id == eos) break;
    generated.push_back(id);
    if (root) write_stdout(stream.push(tokenizer.decode_token(id)));
    if (static_cast<std::int64_t>(generated.size()) == o.max_tokens) break;
    logits = model.forward(std::span(&id, 1), model.kv_cache().seq_len());
  }
  const double t_end = mpi_wtime();
  if (root) {
    write_stdout(stream.finish() + "\n");
    const auto n = static_cast<long long>(generated.size());
    const MpiCommunicator::Stats& st = tensor.stats();
    const MpiCommunicator::Stats& sp = pipeline.stats();
    std::fprintf(stderr,
                 "minillm-mpi: %lld tokens; prompt %lld tokens, first token after %.3f s",
                 n, static_cast<long long>(n_prompt), t_first - t0);
    if (n > 1) std::fprintf(stderr, ", %.1f tok/s after that", static_cast<double>(n - 1) / (t_end - t_first));
    std::fprintf(stderr,
                 "\nminillm-mpi: rank 0 spent %.1f%% of the run communicating (%lld allreduces, "
                 "%lld allgathers; %lld sends, %lld receives, %lld logit broadcasts)\n",
                 100.0 * (st.total_seconds() + sp.total_seconds() + comm.stats().total_seconds()) /
                     (t_end - t0),
                 static_cast<long long>(st.allreduce.calls),
                 static_cast<long long>(st.allgather.calls), static_cast<long long>(sp.send.calls),
                 static_cast<long long>(sp.recv.calls), static_cast<long long>(sp.broadcast.calls));
    if (o.print_ids) {
      std::fprintf(stderr, "prompt ids:");
      for (const std::int32_t id : prompt) std::fprintf(stderr, " %d", id);
      std::fprintf(stderr, "\ngenerated ids:");
      for (const std::int32_t id : generated) std::fprintf(stderr, " %d", id);
      std::fprintf(stderr, "\n");
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  minillm::MpiSession mpi(&argc, &argv);
  Options opts;
  std::string usage_error;
  try {
    opts = parse(argc, argv);
  } catch (const std::exception& e) {
    usage_error = e.what();
  }
  // mpiexec can give ranks different arguments, and a rank that went on would
  // wait forever for one that stopped here. So all stop if any must, and the
  // lowest rank with an error reports it.
  int reporter = usage_error.empty() ? mpi.size() : mpi.rank();
  MPI_Allreduce(MPI_IN_PLACE, &reporter, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (reporter < mpi.size()) {
    if (mpi.rank() == reporter) {
      std::fprintf(stderr, "minillm-mpi: %s\n\n%s", usage_error.c_str(), kUsage.data());
    }
    return 2;
  }
  if (opts.help) {
    if (mpi.rank() == 0) std::fwrite(kUsage.data(), 1, kUsage.size(), stdout);
    return 0;
  }
  try {
    return run(opts, mpi.rank());
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::fprintf(stderr, "minillm-mpi: rank %d: error: %s\n", mpi.rank(), e.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
