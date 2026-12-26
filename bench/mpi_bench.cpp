// minillm_mpi_bench — the tensor-parallel performance study (docs/distributed.md).
//
// Run it under mpirun, once per rank count; bench/mpi/run_study.sh drives
// the whole study. Rank 0 prints a readable summary and one machine-readable
// line per measurement:
//
//   MPIBENCH {"mode":"model","np":4,"threads":1,"phase":"decode",...}
//
// Modes:
//
//   model      SmolLM2-135M, strong scaling: the same model and the same
//              128-token prefill + 64-token greedy decode at every rank
//              count. Per phase: wall time (the slowest rank), and each
//              rank's time inside collectives, by kind, from the
//              MpiCommunicator's MPI_Wtime counters. With --sync-timing a
//              barrier before each collective splits the wait for the
//              slowest rank from the transfer itself; the barrier's own
//              latency, measured idle once per run (barrier_us), is
//              reported so it can be told apart from imbalance.
//              --pp S runs a TP x PP grid instead (docs/pipeline.md): S
//              pipeline stages of np / S tensor-parallel ranks each, with
//              --microbatches M for the prefill; the line then also carries
//              each rank's time in send and recv (recv includes waiting for
//              the previous stage: the pipeline bubble) and in the logits
//              broadcast, and its resident memory after loading.
//              --logits-rank0 (bench only, needs --pp) replaces the logits
//              broadcast by the last stage's argmax and a 4-byte broadcast
//              of the token, to measure what the broadcast costs.
//   synthetic  weak scaling: a random-weight Llama whose heads, MLP width
//              and vocabulary grow with the rank count, so the weights each
//              rank streams per token (its layer slices and its LM-head
//              rows: streamed_mb) stay the same, and so does the allreduce
//              message (n_tokens x hidden). What grows with the rank count:
//              the replicated embedding each rank keeps (resident only, one
//              row read per token), the logits allgather (vocab floats per
//              token) and the argmax over them.
//              --overlap K (both modes) cuts each row-parallel matmul into
//              K chunks and overlaps each chunk's allreduce with the next
//              chunk's compute (Model::set_overlap_chunks); the line then
//              carries the non-blocking allreduce's counters, the time
//              blocked in wait() among them (the communication compute did
//              not hide, plus any wait for a slower rank: --sync-timing
//              barriers only the blocking collectives).
//   allreduce  MPI_Allreduce of 4 B .. 64 MiB of floats, OSU-style: a
//              timed loop per size, the slowest rank's mean per call, min
//              over repetitions; plus every rank's concurrent memcpy rate
//              at the same size, timed the same way. A copy-in/copy-out
//              shared-memory transport moves each byte at least twice, so
//              memcpy is a loose upper bound on its bandwidth, not its
//              ceiling. Feeds the alpha-beta fit and the roofline figure.
//
// Like minillm_bench, it refuses to run from a sanitizer or unoptimized
// build. Each rank uses --threads kernel threads (default 1).

#include <mpi.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#if defined(__linux__)
#include <unistd.h>
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/mpi_communicator.h"
#include "minillm/ops.h"
#include "minillm/parallel.h"
#include "minillm/runtime.h"

namespace {

using namespace minillm;

#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define MINILLM_MPI_BENCH_SANITIZED 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define MINILLM_MPI_BENCH_SANITIZED 1
#endif

struct Options {
  std::string mode = "model";
  std::filesystem::path model_dir = "models/SmolLM2-135M";
  std::string weights = "bf16";
  std::int64_t prompt_tokens = 128;
  std::int64_t decode_tokens = 64;
  int reps = 5;
  int warmup = 1;
  int threads = 1;
  bool sync_timing = false;
  bool plain = false;  ///< np 1 only: a single-process Model, no communicator at all
  int overlap = 1;     ///< Model::set_overlap_chunks; 1 is off
  int pp = 1;          ///< pipeline stages; 1 is tensor parallelism alone
  int microbatches = 1;
  bool logits_rank0 = false;
  bool grid = false;  ///< build the TP x PP grid even at --pp 1
  std::string label;
  // synthetic, per rank
  std::int64_t syn_layers = 16;
  std::int64_t syn_hidden = 1024;
  std::int64_t syn_heads = 4;
  std::int64_t syn_kv = 1;
  std::int64_t syn_ffn = 1024;
  std::int64_t syn_vocab = 8192;
  // allreduce
  std::int64_t min_bytes = 4;
  std::int64_t max_bytes = std::int64_t{64} << 20;
  double target_ms = 40.0;
};

constexpr std::string_view kUsage = R"(usage: mpirun -np N minillm_mpi_bench [options]

  --mode model|synthetic|allreduce   (default model)
  --model-dir DIR       checkpoint for --mode model (default models/SmolLM2-135M)
  --weights F           f32, bf16 or q8_0 (default bf16)
  --prompt-tokens N     prefill length (default 128)
  --decode-tokens N     greedy steps after it (default 64)
  --reps N              timed repetitions (default 5), after --warmup N (default 1)
  --threads N           kernel threads per rank (default 1)
  --sync-timing         barrier before each blocking collective: split wait from transfer
  --overlap K           cut each row-parallel matmul into K chunks and overlap
                        their allreduces with compute (default 1: off)
  --pp S                pipeline stages: a grid of S stages x np / S TP ranks
  --microbatches M      prefill micro-batches with --pp (default 1)
  --grid                the grid path (and its memory fields) even at --pp 1
  --logits-rank0        with --pp: broadcast the last stage's argmax, not its logits
  --plain               np 1 only: a plain single-process Model, no communicator
  --label TEXT          copied into every MPIBENCH line
  --syn-layers/-hidden/-heads/-kv/-ffn/-vocab N
                        synthetic model, per rank (defaults 16/1024/4/1/1024/8192;
                        hidden and layers are the same at every rank count)
  --min-bytes N --max-bytes N --target-ms MS   allreduce sweep (4 B .. 64 MiB, 40 ms)
)";

/// Parses all of `text` as a T >= min. Anything else, a value T cannot hold
/// included, is an std::invalid_argument naming the flag.
template <class T>
T parse_int(const std::string& flag, const std::string& text, T min) {
  T v{};
  const char* last = text.data() + text.size();
  const auto [end, ec] = std::from_chars(text.data(), last, v);
  if (ec != std::errc{} || end != last || v < min) {
    throw std::invalid_argument(flag + " needs an integer >= " + std::to_string(min) + ", got '" +
                                text + "'");
  }
  return v;
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
      return argv[++i];
    };
    if (a == "--mode") o.mode = value();
    else if (a == "--model-dir") o.model_dir = value();
    else if (a == "--weights") o.weights = value();
    else if (a == "--prompt-tokens") o.prompt_tokens = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--decode-tokens") o.decode_tokens = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--reps") o.reps = parse_int<int>(a, value(), 1);
    else if (a == "--warmup") o.warmup = parse_int<int>(a, value(), 0);
    else if (a == "--threads") o.threads = parse_int<int>(a, value(), 1);
    else if (a == "--sync-timing") o.sync_timing = true;
    else if (a == "--plain") o.plain = true;
    else if (a == "--overlap") o.overlap = parse_int<int>(a, value(), 1);
    else if (a == "--label") o.label = value();
    else if (a == "--pp") o.pp = parse_int<int>(a, value(), 1);
    else if (a == "--microbatches") o.microbatches = parse_int<int>(a, value(), 1);
    else if (a == "--logits-rank0") o.logits_rank0 = true;
    else if (a == "--grid") o.grid = true;
    else if (a == "--syn-layers") o.syn_layers = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--syn-hidden") o.syn_hidden = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--syn-heads") o.syn_heads = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--syn-kv") o.syn_kv = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--syn-ffn") o.syn_ffn = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--syn-vocab") o.syn_vocab = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--min-bytes") o.min_bytes = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--max-bytes") o.max_bytes = parse_int<std::int64_t>(a, value(), 1);
    else if (a == "--target-ms") o.target_ms = parse_int<int>(a, value(), 1);
    else if (a == "--help" || a == "-h") throw std::invalid_argument("");
    else throw std::invalid_argument("unknown argument '" + a + "'");
  }
  if (o.mode != "model" && o.mode != "synthetic" && o.mode != "allreduce") {
    throw std::invalid_argument("--mode must be model, synthetic or allreduce");
  }
  if (o.weights != "f32" && o.weights != "bf16" && o.weights != "q8_0") {
    throw std::invalid_argument("--weights must be f32, bf16 or q8_0");
  }
  if (o.logits_rank0 && o.pp < 2) throw std::invalid_argument("--logits-rank0 needs --pp >= 2");
  if (o.plain && o.pp > 1) throw std::invalid_argument("--pp cannot go with --plain");
  if (o.plain && o.overlap > 1) {
    throw std::invalid_argument("--overlap needs a communicator: it cannot go with --plain");
  }
  // Sizes are whole floats, doubling from min to max, and a count MPI's int
  // can hold.
  if (o.min_bytes < 4 || o.min_bytes % 4 != 0 || o.max_bytes < o.min_bytes ||
      o.max_bytes / 4 > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("--min-bytes must be a positive multiple of 4, at most --max-bytes, "
                                "and --max-bytes / 4 must fit an int");
  }
  return o;
}

DType dtype_of(const std::string& w) {
  return w == "f32" ? DType::F32 : w == "bf16" ? DType::BF16 : DType::Q8_0;
}

/// Load average, for the record: a number measured at load 20 is not one
/// measured at load 2.
double load_average() {
  double l[3] = {0, 0, 0};
  return getloadavg(l, 3) > 0 ? l[0] : -1.0;
}

/// The common head of every MPIBENCH line.
std::string head(const Options& o, const char* mode, int np) {
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "{\"mode\":\"%s\",\"np\":%d,\"threads\":%d,\"weights\":\"%s\",\"sync_timing\":%s,"
                "\"plain\":%s,\"overlap\":%d,\"pp\":%d,\"tp\":%d,\"microbatches\":%d,"
                "\"logits\":\"%s\",\"label\":\"%s\",\"load1\":%.2f",
                mode, np, o.threads, o.weights.c_str(), o.sync_timing ? "true" : "false",
                o.plain ? "true" : "false", o.overlap, o.pp, np / o.pp, o.microbatches,
                o.logits_rank0 ? "rank0" : "broadcast", o.label.c_str(), load_average());
  return buf;
}

// ---------------------------------------------------------------------------
// Synthetic weights (weak scaling)
// ---------------------------------------------------------------------------

/// splitmix64: a fixed, fast stream per (name, rank).
std::uint64_t mix(std::uint64_t& s) {
  std::uint64_t z = (s += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

std::uint64_t seed_of(const std::string& name, int rank) {
  std::uint64_t h = 1469598103934665603ull ^ static_cast<std::uint64_t>(rank);
  for (const char c : name) h = (h ^ static_cast<unsigned char>(c)) * 1099511628211ull;
  return h;
}

/// Uniform in [-scale, scale) (or [1 - scale, 1 + scale) for a norm), as F32
/// and then in `dtype`.
Tensor random_weight(const std::string& name, const Shape& shape, int rank, DType dtype,
                     bool norm) {
  Tensor t = Tensor::zeros(shape);
  std::uint64_t s = seed_of(name, rank);
  const float scale = norm ? 0.2f : 1.0f / std::sqrt(static_cast<float>(shape[shape.ndim() - 1]));
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    const float u = static_cast<float>(mix(s) >> 40) / static_cast<float>(1u << 24);  // [0, 1)
    t.f32()[i] = (norm ? 1.0f : 0.0f) + scale * (2.0f * u - 1.0f);
  }
  if (norm || dtype == DType::F32) return t;
  return dtype == DType::BF16 ? convert_to_bf16(t) : quantize_q8_0(t);
}

/// The synthetic model at `np` ranks: per-rank widths times np, hidden and
/// depth fixed.
ModelConfig synthetic_config(const Options& o, int np) {
  ModelConfig c;
  c.vocab_size = o.syn_vocab * np;
  c.hidden_size = o.syn_hidden;
  c.intermediate_size = o.syn_ffn * np;
  c.num_hidden_layers = o.syn_layers;
  c.num_attention_heads = o.syn_heads * np;
  c.num_key_value_heads = o.syn_kv * np;
  c.head_dim = 64;
  c.max_position_embeddings = 4096;
  c.rms_norm_eps = 1e-5f;
  c.rope_theta = 10000.0f;
  c.tie_word_embeddings = true;
  c.model_type = "llama";
  return c;
}

/// This rank's shard of the synthetic model, generated directly: the full
/// model at 8 ranks would not fit in one rank's memory, and nothing needs
/// it. Replicated tensors (embedding, norms) are seeded by name alone, so
/// every rank holds the same ones, as the replicated residual stream needs.
Weights synthetic_shard(const ModelConfig& c, const RankShard& shard, int rank, DType dtype) {
  const ModelConfig local = shard_config(c, shard);
  const std::int64_t h = c.hidden_size;
  Weights w;
  w.insert("model.embed_tokens.weight",
           random_weight("model.embed_tokens.weight", Shape{c.vocab_size, h}, 0, dtype, false));
  for (std::int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    const auto add = [&](const std::string& n, const Shape& shape, bool replicated, bool norm) {
      w.insert(p + n, random_weight(p + n, shape, replicated ? 0 : rank + 1, dtype, norm));
    };
    add("input_layernorm.weight", Shape{h}, true, true);
    add("self_attn.q_proj.weight", Shape{local.q_dim(), h}, false, false);
    add("self_attn.k_proj.weight", Shape{local.kv_dim(), h}, false, false);
    add("self_attn.v_proj.weight", Shape{local.kv_dim(), h}, false, false);
    add("self_attn.o_proj.weight", Shape{h, local.q_dim()}, false, false);
    add("post_attention_layernorm.weight", Shape{h}, true, true);
    add("mlp.gate_proj.weight", Shape{local.intermediate_size, h}, false, false);
    add("mlp.up_proj.weight", Shape{local.intermediate_size, h}, false, false);
    add("mlp.down_proj.weight", Shape{h, local.intermediate_size}, false, false);
  }
  w.insert("model.norm.weight", random_weight("model.norm.weight", Shape{h}, 0, dtype, true));
  return w;
}

// ---------------------------------------------------------------------------
// Prefill + decode timing (model and synthetic)
// ---------------------------------------------------------------------------

/// One rank's numbers for one phase of one repetition.
struct PhaseSample {
  double seconds = 0;
  double allreduce = 0, allgather = 0, broadcast = 0;  ///< inside blocking collectives
  double wait = 0;                                     ///< sync-timing barriers
  double allreduce_calls = 0;
  double allreduce_bytes = 0;
  double allgather_bytes = 0;
  double syncs = 0;  ///< sync-timing barriers
  // The non-blocking allreduce (--overlap):
  double iallreduce_calls = 0;
  double iallreduce_bytes = 0;
  double iallreduce_issue = 0;  ///< inside MPI_Iallreduce and progress()'s MPI_Test
  double iallreduce_wait = 0;   ///< blocked in wait(): communication not hidden, and rank skew
  double iallreduce_done_before_wait = 0;
  double send = 0, recv = 0, pp_broadcast = 0;  ///< the pipeline group's
};
constexpr int kFields = 17;

void record(PhaseSample& s, const MpiCommunicator::Stats& st) {
  s.allreduce = st.allreduce.seconds;
  s.allgather = st.allgather.seconds;
  s.broadcast = st.broadcast.seconds;
  s.wait = st.allreduce.wait_seconds + st.allgather.wait_seconds + st.broadcast.wait_seconds;
  s.allreduce_calls = static_cast<double>(st.allreduce.calls);
  s.allreduce_bytes = static_cast<double>(st.allreduce.bytes);
  s.allgather_bytes = static_cast<double>(st.allgather.bytes);
  s.syncs = static_cast<double>(st.allreduce.syncs + st.allgather.syncs + st.broadcast.syncs);
  s.iallreduce_calls = static_cast<double>(st.iallreduce.calls);
  s.iallreduce_bytes = static_cast<double>(st.iallreduce.bytes);
  s.iallreduce_issue = st.iallreduce.start_seconds + st.iallreduce.progress_seconds;
  s.iallreduce_wait = st.iallreduce.wait_seconds;
  s.iallreduce_done_before_wait = static_cast<double>(st.iallreduce.done_before_wait);
}

void record_pipeline(PhaseSample& s, const MpiCommunicator::Stats& st) {
  s.send = st.send.seconds;
  s.recv = st.recv.seconds;
  s.pp_broadcast = st.broadcast.seconds;
}

/// Prints one phase of one repetition: the slowest rank's wall time, and
/// the mean and max over ranks of the time in collectives.
void emit_phase(const Options& o, const char* mode, int np, int rep, const char* phase,
                std::int64_t tokens, const PhaseSample& mine, MPI_Comm world,
                const std::string& extra) {
  const double fields[kFields] = {mine.seconds,          mine.allreduce,       mine.allgather,
                                  mine.broadcast,        mine.wait,            mine.allreduce_calls,
                                  mine.allreduce_bytes,  mine.allgather_bytes, mine.syncs,
                                  mine.iallreduce_calls, mine.iallreduce_bytes, mine.iallreduce_issue,
                                  mine.iallreduce_wait,  mine.iallreduce_done_before_wait,
                                  mine.send,             mine.recv,            mine.pp_broadcast};
  int rank = 0;
  MPI_Comm_rank(world, &rank);
  std::vector<double> all(static_cast<std::size_t>(np) * kFields);
  MPI_Gather(fields, kFields, MPI_DOUBLE, all.data(), kFields, MPI_DOUBLE, 0, world);
  if (rank != 0) return;
  const auto stat = [&](int f, bool max) {
    double v = max ? 0.0 : 0.0;
    for (int r = 0; r < np; ++r) {
      const double x = all[static_cast<std::size_t>(r * kFields + f)];
      v = max ? std::max(v, x) : v + x / np;
    }
    return v;
  };
  const double wall = stat(0, true);
  std::printf(
      "MPIBENCH %s,\"rep\":%d,\"phase\":\"%s\",\"tokens\":%lld,\"wall_s\":%.6f,\"tok_s\":%.3f,"
      "\"rank_s\":[",
      head(o, mode, np).c_str(), rep, phase, static_cast<long long>(tokens), wall,
      static_cast<double>(tokens) / wall);
  for (int r = 0; r < np; ++r) std::printf("%s%.6f", r ? "," : "", all[static_cast<std::size_t>(r * kFields)]);
  // Per rank, so a figure can split each stage's time.
  const auto per_rank = [&](const char* name, int f) {
    std::printf("],\"%s\":[", name);
    for (int r = 0; r < np; ++r) std::printf("%s%.6f", r ? "," : "", all[static_cast<std::size_t>(r * kFields + f)]);
  };
  per_rank("send_s", 14);
  per_rank("recv_s", 15);
  per_rank("pp_broadcast_s", 16);
  per_rank("allreduce_s", 1);
  per_rank("allgather_s", 2);
  std::printf(
      "],\"allreduce_s_mean\":%.6f,\"allreduce_s_max\":%.6f,\"allgather_s_mean\":%.6f,"
      "\"broadcast_s_mean\":%.6f,\"wait_s_mean\":%.6f,\"wait_s_max\":%.6f,\"allreduce_calls\":%.0f,"
      "\"allreduce_bytes\":%.0f,\"allgather_bytes\":%.0f,\"syncs\":%.0f,\"iallreduce_calls\":%.0f,"
      "\"iallreduce_bytes\":%.0f,\"iallreduce_issue_s_mean\":%.6f,\"iallreduce_wait_s_mean\":%.6f,"
      "\"iallreduce_wait_s_max\":%.6f,\"iallreduce_done_before_wait_mean\":%.1f%s}\n",
      stat(1, false), stat(1, true), stat(2, false), stat(3, false), stat(4, false), stat(4, true),
      stat(5, true), stat(6, true), stat(7, true), stat(8, true), stat(9, true), stat(10, true),
      stat(11, false), stat(12, false), stat(12, true), stat(13, false), extra.c_str());
  std::fflush(stdout);
}

/// Times prefill and decode on `model`; `comm` is null for --plain.
void time_model(const Options& o, const char* mode, Model& model, MpiCommunicator* comm,
                int np, const std::string& extra, MpiCommunicator* pipe = nullptr) {
  const std::int64_t vocab = model.config().vocab_size;
  std::vector<std::int32_t> prompt(static_cast<std::size_t>(o.prompt_tokens));
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    prompt[i] = static_cast<std::int32_t>((static_cast<std::int64_t>(i) * 7919 + 13) % vocab);
  }
  MPI_Comm world = MPI_COMM_WORLD;
  model.set_overlap_chunks(o.overlap);
  model.set_pipeline_microbatches(o.microbatches);
  const auto stats = [&]() { return comm ? comm->stats() : MpiCommunicator::Stats{}; };
  // An idle barrier's latency, the slowest rank's mean over many: part of
  // every sync-timing wait even when the ranks arrive together.
  double barrier = 0;
  {
    for (int i = 0; i < 100; ++i) MPI_Barrier(world);
    constexpr int kBarriers = 2000;
    const double t0 = MPI_Wtime();
    for (int i = 0; i < kBarriers; ++i) MPI_Barrier(world);
    const double mine = (MPI_Wtime() - t0) / kBarriers;
    MPI_Allreduce(&mine, &barrier, 1, MPI_DOUBLE, MPI_MAX, world);
  }
  char note[64];
  std::snprintf(note, sizeof(note), ",\"barrier_us\":%.4f", barrier * 1e6);
  const std::string tail = extra + note;
  for (int rep = -o.warmup; rep < o.reps; ++rep) {
    PhaseSample pre, dec;
    model.reset();
    MPI_Barrier(world);
    if (comm) comm->reset_stats();
    if (pipe) pipe->reset_stats();
    double t0 = MPI_Wtime();
    std::span<const float> logits = model.forward(prompt, 0);
    pre.seconds = MPI_Wtime() - t0;
    record(pre, stats());
    if (pipe) record_pipeline(pre, pipe->stats());

    MPI_Barrier(world);
    if (comm) comm->reset_stats();
    if (pipe) pipe->reset_stats();
    t0 = MPI_Wtime();
    for (std::int64_t i = 0; i < o.decode_tokens; ++i) {
      const Tensor row = Tensor::wrap(const_cast<float*>(logits.data()), Shape{vocab});
      const std::int32_t next = ops::argmax(row);
      logits = model.forward(std::span(&next, 1), o.prompt_tokens + i);
    }
    dec.seconds = MPI_Wtime() - t0;
    record(dec, stats());
    if (pipe) record_pipeline(dec, pipe->stats());
    if (rep < 0) continue;
    emit_phase(o, mode, np, rep, "prefill", o.prompt_tokens, pre, world, tail);
    emit_phase(o, mode, np, rep, "decode", o.decode_tokens, dec, world, tail);
  }
}

std::string shard_note(const Model& m) {
  const RankShard& s = m.shard();
  char buf[160];
  std::snprintf(buf, sizeof(buf), ",\"rank0_q_heads\":%lld,\"rank0_kv_heads\":%lld,\"rank0_ffn\":%lld",
                static_cast<long long>(s.q_heads.size()), static_cast<long long>(s.kv_heads.size()),
                static_cast<long long>(s.ffn.size()));
  return buf;
}

/// Resident memory of this process, MB; -1 where it cannot be read.
double resident_mb() {
#if defined(__APPLE__)
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info),
                &count) != KERN_SUCCESS) {
    return -1.0;
  }
  return static_cast<double>(info.resident_size) / 1e6;
#elif defined(__linux__)
  // /proc/self/statm: total and resident pages.
  long pages = 0, resident = 0;
  std::FILE* f = std::fopen("/proc/self/statm", "r");
  if (f == nullptr) return -1.0;
  const int got = std::fscanf(f, "%ld %ld", &pages, &resident);
  std::fclose(f);
  if (got != 2) return -1.0;
  return static_cast<double>(resident) * static_cast<double>(sysconf(_SC_PAGESIZE)) / 1e6;
#else
  return -1.0;
#endif
}

/// The pipeline group, except that the logits broadcast becomes the last
/// stage's argmax and a 4-byte broadcast of the token (--logits-rank0).
/// Receivers turn the token into a one-hot row in the logits buffer, which
/// no non-last stage writes otherwise, so only two floats change per step.
/// What forward() then returns on other stages is not the logits: it is a
/// bench-only measurement of what the broadcast costs, not a mode of the
/// engine.
class TokenBroadcast final : public Communicator {
 public:
  TokenBroadcast(MpiCommunicator& c, std::int64_t vocab) : c_(c), vocab_(vocab) {}
  int rank() const override { return c_.rank(); }
  int size() const override { return c_.size(); }
  void allreduce_sum(float* d, std::int64_t n) override { c_.allreduce_sum(d, n); }
  void allgatherv(const float* s, float* r, std::span<const std::int64_t> counts,
                  std::span<const std::int64_t> displs) override {
    c_.allgatherv(s, r, counts, displs);
  }
  void send(const float* d, std::int64_t n, int dest) override { c_.send(d, n, dest); }
  void recv(float* d, std::int64_t n, int src) override { c_.recv(d, n, src); }
  void broadcast(void* data, std::int64_t bytes, int root) override {
    if (bytes != vocab_ * static_cast<std::int64_t>(sizeof(float))) {
      c_.broadcast(data, bytes, root);
      return;
    }
    auto* logits = static_cast<float*>(data);
    std::int32_t token = 0;
    if (c_.rank() == root) {
      token = ops::argmax(Tensor::wrap(logits, Shape{vocab_}));
    }
    c_.broadcast(&token, sizeof(token), root);
    if (c_.rank() == root) return;
    if (logits != buffer_) {
      std::fill(logits, logits + vocab_, 0.0f);
      buffer_ = logits;
      last_ = -1;
    }
    if (last_ >= 0) logits[last_] = 0.0f;
    logits[token] = 1.0f;
    last_ = token;
  }

 private:
  MpiCommunicator& c_;
  std::int64_t vocab_;
  float* buffer_ = nullptr;
  std::int32_t last_ = -1;
};

/// --pp: a TP x PP grid of the world (grid_position's layout).
void run_grid(const Options& o, int rank, int np) {
  if (np % o.pp != 0) throw std::invalid_argument("--pp must divide the rank count");
  const int tp = np / o.pp;
  const std::int64_t max_seq = o.prompt_tokens + o.decode_tokens;
  const GridPosition at = grid_position(rank, tp, o.pp);
  MpiCommunicator tensor(at.stage, at.tp_rank);
  MpiCommunicator pipeline(at.tp_rank, at.stage);
  tensor.set_sync_timing(o.sync_timing);
  const ModelConfig cfg = ModelConfig::from_json_file(o.model_dir / "config.json");
  TokenBroadcast token_only(pipeline, cfg.vocab_size);
  Communicator* pipe = o.logits_rank0 ? static_cast<Communicator*>(&token_only) : &pipeline;
  // What from_dir does, spelled out so the weights this rank keeps can be
  // counted: resident memory after loading also holds freed checkpoint
  // pages macOS malloc keeps (docs/distributed.md), so it overstates them.
  Weights w = load_checkpoint(o.model_dir);
  const ShardRange layers = plan_pipeline(cfg, o.pp)[static_cast<std::size_t>(at.stage)];
  w = stage_weights(w, cfg, layers, at.stage, o.pp);
  if (tp > 1) {
    w = shard_weights(w, cfg,
                      plan_tensor_parallel(cfg, tp)[static_cast<std::size_t>(at.tp_rank)]);
  }
  if (dtype_of(o.weights) == DType::BF16) convert_weights_bf16(w, cfg);
  if (dtype_of(o.weights) == DType::Q8_0) quantize_weights_q8_0(w, cfg);
  const double weights_mb = static_cast<double>(w.bytes()) / 1e6;
  Model m(cfg, std::move(w), max_seq, ParallelGroups{tp > 1 ? &tensor : nullptr, pipe});
  double weights_max = 0;
  MPI_Reduce(&weights_mb, &weights_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);
  const double rss = resident_mb();
  double rss_max = 0, rss_sum = 0;
  MPI_Reduce(&rss, &rss_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&rss, &rss_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    std::fprintf(stderr,
                 "minillm_mpi_bench: grid %d TP x %d stages, %s, mb %d, logits %s, rank 0 holds "
                 "layers [%lld, %lld), rss max %.0f MB\n",
                 tp, o.pp, o.weights.c_str(), o.microbatches,
                 o.logits_rank0 ? "rank0" : "broadcast",
                 static_cast<long long>(m.layers().begin), static_cast<long long>(m.layers().end),
                 rss_max);
  }
  char extra[200];
  std::snprintf(extra, sizeof(extra),
                ",\"rank0_layers\":%lld,\"weights_mb_max\":%.1f,\"rss_mb_max\":%.1f,"
                "\"rss_mb_mean\":%.1f,\"kv_mb\":%.2f",
                static_cast<long long>(m.layers().size()), weights_max, rss_max, rss_sum / np,
                static_cast<double>(m.kv_cache().bytes()) / 1e6);
  time_model(o, "model", m, &tensor, np, shard_note(m) + extra, &pipeline);
}

void run_model(const Options& o, int rank, int np) {
  const std::int64_t max_seq = o.prompt_tokens + o.decode_tokens;
  if (o.pp > 1 || o.grid) {
    if (o.plain) throw std::invalid_argument("--grid cannot go with --plain");
    run_grid(o, rank, np);
    return;
  }
  if (o.plain) {
    if (np != 1) throw std::invalid_argument("--plain needs exactly one rank");
    Model m = Model::from_dir(o.model_dir, max_seq, dtype_of(o.weights));
    time_model(o, "model", m, nullptr, np, shard_note(m));
    return;
  }
  MpiCommunicator comm;
  comm.set_sync_timing(o.sync_timing);
  Model m = Model::from_dir(o.model_dir, max_seq, dtype_of(o.weights), comm);
  if (rank == 0) {
    std::fprintf(stderr,
                 "minillm_mpi_bench: model, %d ranks x %d threads, %s, overlap %d, rank 0 holds %lld "
                 "query heads\n",
                 np, o.threads, o.weights.c_str(), o.overlap,
                 static_cast<long long>(m.shard().q_heads.size()));
  }
  time_model(o, "model", m, &comm, np, shard_note(m));
}

void run_synthetic(const Options& o, int rank, int np) {
  const ModelConfig c = synthetic_config(o, np);
  const RankShard shard = plan_tensor_parallel(c, np)[static_cast<std::size_t>(rank)];
  MpiCommunicator comm;
  comm.set_sync_timing(o.sync_timing);
  Weights w = synthetic_shard(c, shard, rank, dtype_of(o.weights));
  const double shard_mb = static_cast<double>(w.bytes()) / 1e6;
  // What a decode step reads: everything but the replicated embedding, plus
  // the embedding rows this rank's LM head (tied) multiplies by.
  const double embed = static_cast<double>(w.get("model.embed_tokens.weight").nbytes());
  const double streamed_mb =
      (static_cast<double>(w.bytes()) - embed +
       embed * static_cast<double>(shard.vocab.size()) / static_cast<double>(c.vocab_size)) /
      1e6;
  Model m(c, std::move(w), o.prompt_tokens + o.decode_tokens, comm);
  char extra[200];
  std::snprintf(extra, sizeof(extra),
                ",\"layers\":%lld,\"hidden\":%lld,\"heads\":%lld,\"ffn\":%lld,\"vocab\":%lld,"
                "\"shard_mb\":%.1f,\"streamed_mb\":%.1f",
                static_cast<long long>(c.num_hidden_layers), static_cast<long long>(c.hidden_size),
                static_cast<long long>(c.num_attention_heads),
                static_cast<long long>(c.intermediate_size), static_cast<long long>(c.vocab_size),
                shard_mb, streamed_mb);
  if (rank == 0) {
    std::fprintf(stderr,
                 "minillm_mpi_bench: synthetic, %d ranks, %lld heads, ffn %lld, %.1f MB per rank, "
                 "overlap %d\n",
                 np, static_cast<long long>(c.num_attention_heads),
                 static_cast<long long>(c.intermediate_size), shard_mb, o.overlap);
  }
  time_model(o, "synthetic", m, &comm, np, extra);
}

// ---------------------------------------------------------------------------
// Allreduce sweep
// ---------------------------------------------------------------------------

void run_allreduce(const Options& o, int rank, int np) {
  MPI_Comm world = MPI_COMM_WORLD;
  const std::int64_t max_count = o.max_bytes / 4;
  std::vector<float> buf(static_cast<std::size_t>(max_count), 0.0f);
  std::vector<float> src(static_cast<std::size_t>(max_count), 0.0f), dst(buf.size(), 0.0f);
  for (std::int64_t bytes = o.min_bytes; bytes <= o.max_bytes; bytes *= 2) {
    const int count = static_cast<int>(bytes / 4);
    // Calibrate on rank 0 so every rank runs the same number of calls.
    int iters = 1;
    for (int i = 0; i < 5; ++i) MPI_Allreduce(MPI_IN_PLACE, buf.data(), count, MPI_FLOAT, MPI_SUM, world);
    MPI_Barrier(world);
    double t0 = MPI_Wtime();
    for (int i = 0; i < 10; ++i) MPI_Allreduce(MPI_IN_PLACE, buf.data(), count, MPI_FLOAT, MPI_SUM, world);
    double per = (MPI_Wtime() - t0) / 10.0;
    iters = static_cast<int>(std::clamp(o.target_ms * 1e-3 / std::max(per, 1e-9), 10.0, 100000.0));
    MPI_Bcast(&iters, 1, MPI_INT, 0, world);

    std::vector<double> means;
    for (int r = 0; r < o.reps; ++r) {
      MPI_Barrier(world);
      t0 = MPI_Wtime();
      for (int i = 0; i < iters; ++i) MPI_Allreduce(MPI_IN_PLACE, buf.data(), count, MPI_FLOAT, MPI_SUM, world);
      double mine = (MPI_Wtime() - t0) / iters, slowest = 0;
      MPI_Reduce(&mine, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, world);
      means.push_back(slowest);
    }
    // Every rank copying `bytes` at once, timed like the allreduce: a warm
    // copy, then reps timed loops, the slowest rank's mean, min over reps.
    // At least 1 MiB copied per timed loop, so that a loop of tiny copies
    // still spans many MPI_Wtime ticks.
    const int copies = static_cast<int>(
        std::max<std::int64_t>({1, iters / 2, ((std::int64_t{1} << 20) + bytes - 1) / bytes}));
    std::memcpy(dst.data(), src.data(), static_cast<std::size_t>(bytes));
    double copy_slowest = 1e300;
    for (int r = 0; r < o.reps; ++r) {
      MPI_Barrier(world);
      t0 = MPI_Wtime();
      for (int i = 0; i < copies; ++i) {
        std::memcpy(dst.data(), src.data(), static_cast<std::size_t>(bytes));
        src[static_cast<std::size_t>(i) % src.size()] = dst[0];  // keep the copy live
      }
      double copy_mine = (MPI_Wtime() - t0) / copies, slowest = 0;
      MPI_Reduce(&copy_mine, &slowest, 1, MPI_DOUBLE, MPI_MAX, 0, world);
      copy_slowest = std::min(copy_slowest, slowest);
    }
    if (rank != 0) continue;
    std::sort(means.begin(), means.end());
    const double best = means.front(), median = means[means.size() / 2];
    // NCCL's convention: algbw = bytes / t; busbw = algbw * 2(p-1)/p, the
    // per-rank traffic of a bandwidth-optimal allreduce.
    const double algbw = static_cast<double>(bytes) / best / 1e9;
    const double busbw = np > 1 ? algbw * 2.0 * (np - 1) / np : 0.0;
    std::printf(
        "MPIBENCH %s,\"bytes\":%lld,\"iters\":%d,\"t_min_us\":%.4f,\"t_median_us\":%.4f,"
        "\"algbw_gbs\":%.4f,\"busbw_gbs\":%.4f,\"memcpy_us\":%.4f,\"memcpy_gbs\":%.4f}\n",
        head(o, "allreduce", np).c_str(), static_cast<long long>(bytes), iters, best * 1e6,
        median * 1e6, algbw, busbw, copy_slowest * 1e6,
        copy_slowest > 0 ? static_cast<double>(bytes) / copy_slowest / 1e9 : 0.0);
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  MpiSession mpi(&argc, &argv);
  Options o;
  try {
    o = parse(argc, argv);
  } catch (const std::exception& e) {
    if (mpi.rank() == 0) {
      if (*e.what() != '\0') std::fprintf(stderr, "minillm_mpi_bench: %s\n\n", e.what());
      std::fwrite(kUsage.data(), 1, kUsage.size(), stderr);
    }
    return 2;
  }
#if defined(MINILLM_MPI_BENCH_SANITIZED) || !defined(NDEBUG)
  if (mpi.rank() == 0) {
    std::fprintf(stderr, "minillm_mpi_bench: refusing to time a sanitizer or unoptimized build\n");
  }
  return 2;
#endif
  try {
    set_num_threads(o.threads);
    if (o.mode == "model") run_model(o, mpi.rank(), mpi.size());
    if (o.mode == "synthetic") run_synthetic(o, mpi.rank(), mpi.size());
    if (o.mode == "allreduce") run_allreduce(o, mpi.rank(), mpi.size());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "minillm_mpi_bench: rank %d: %s\n", mpi.rank(), e.what());
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  return 0;
}
