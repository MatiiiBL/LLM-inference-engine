// Tensor parallelism over MPI: one process per rank. ctest runs this binary
// under mpirun at 1, 2 and 4 ranks (tests/CMakeLists.txt).
//
//   * MpiCommunicator: allreduce, allgatherv with uneven counts, broadcast,
//     the per-kind counters and sync timing; the non-blocking allreduce
//     (several in flight, progress, wait) and its own counters.
//   * A tiny random model against the single-process model each rank also
//     builds: logits at every step, greedy ids, bit-identical replicated
//     state across ranks.
//   * SmolLM2-135M in f32, bf16 and q8_0 against the oracle with the
//     single-process tolerances: every hidden state, the logits, greedy ids
//     id for id, and each rank's KV-cache slice against torch's keys and
//     values; from_dir(..., comm) against the in-memory shard.
//   * Overlap (Model::set_overlap_chunks): the tiny model with K in
//     {2, 3, 7} against the non-overlapped tensor-parallel model, every
//     format, prefill and decode; SmolLM2 f32 with overlap on against the
//     oracle, greedy ids id for id.
//   * Release only: the Q8_0 KL gate of tests/model, with the Q8_0 engine
//     tensor-parallel and the fp32 engine single-process on rank 0, against
//     the same budget.
//
// Checks run after a case's collectives, and the cross-rank fingerprint is
// gathered before them, so a failed REQUIRE on one rank cannot leave the
// others waiting in a collective.

#include <doctest/doctest.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "common/allclose.h"
#include "common/oracle.h"
#include "common/random.h"
#include "common/tolerances.h"
#include "minillm/config.h"
#include "minillm/loader.h"
#include "minillm/model.h"
#include "minillm/mpi_communicator.h"
#include "minillm/ops.h"
#include "minillm/parallel.h"
#include "model/q8_0_eval_ids.h"
#include "parallel/tp_oracle.h"

using namespace minillm;
using namespace minillm::test;
using namespace minillm::test::tp;

namespace {

MpiCommunicator& comm() {
  static MpiCommunicator c;
  return c;
}

/// Every rank's value of x, in rank order.
std::vector<std::uint64_t> gather(std::uint64_t x) {
  std::vector<std::uint64_t> all(static_cast<std::size_t>(comm().size()));
  MPI_Allgather(&x, 1, MPI_UINT64_T, all.data(), 1, MPI_UINT64_T, MPI_COMM_WORLD);
  return all;
}

bool all_equal(const std::vector<std::uint64_t>& v) {
  return std::all_of(v.begin(), v.end(), [&](std::uint64_t x) { return x == v.front(); });
}

std::uint64_t bits_of(std::span<const float> v) {
  std::uint64_t h = 1469598103934665603ull;
  const auto* p = reinterpret_cast<const unsigned char*>(v.data());
  for (std::size_t i = 0; i < v.size_bytes(); ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

std::string at_rank() {
  return "world " + std::to_string(comm().size()) + " rank " + std::to_string(comm().rank());
}

}  // namespace

// ===========================================================================
// MpiCommunicator
// ===========================================================================

TEST_CASE("MpiCommunicator: allreduce sums, identically on every rank") {
  MpiCommunicator& c = comm();
  const int world = c.size();
  const int me = c.rank();
  // Values whose float sum depends on the order of the additions, so a rank
  // that summed in another order would disagree in the last bits.
  std::vector<float> x(1000);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = std::ldexp(1.0f + 0.001f * static_cast<float>(i), me * 7) / 3.0f;
  }
  std::vector<float> expected(x.size(), 0.0f);
  for (std::size_t i = 0; i < x.size(); ++i) {
    double sum = 0.0;
    for (int r = 0; r < world; ++r) sum += std::ldexp(1.0f + 0.001f * static_cast<float>(i), r * 7) / 3.0f;
    expected[i] = static_cast<float>(sum);
  }
  c.reset_stats();
  c.allreduce_sum(x.data(), static_cast<std::int64_t>(x.size()));
  const std::vector<std::uint64_t> bits = gather(bits_of(x));
  CHECK(all_equal(bits));
  for (std::size_t i = 0; i < x.size(); ++i) {
    CHECK(std::fabs(x[i] - expected[i]) <= 1e-6f * std::fabs(expected[i]));
  }
  CHECK(c.stats().allreduce.calls == 1);
  CHECK(c.stats().allreduce.bytes == 4000);
  CHECK(c.stats().allreduce.syncs == 0);  // sync timing is off
  CHECK(c.stats().allreduce.wait_seconds == 0.0);
}

TEST_CASE("MpiCommunicator: allgatherv with uneven counts, and broadcast") {
  MpiCommunicator& c = comm();
  const int world = c.size();
  const int me = c.rank();
  std::vector<std::int64_t> counts, displs;
  std::int64_t total = 0;
  for (int r = 0; r < world; ++r) {
    counts.push_back(r + 2);
    displs.push_back(total);
    total += r + 2;
  }
  std::vector<float> send(static_cast<std::size_t>(me + 2));
  for (std::size_t i = 0; i < send.size(); ++i) send[i] = static_cast<float>(100 * me + static_cast<int>(i));
  std::vector<float> recv(static_cast<std::size_t>(total), -1.0f);
  c.reset_stats();
  c.set_sync_timing(true);
  c.allgatherv(send.data(), recv.data(), counts, displs);
  c.set_sync_timing(false);
  for (int r = 0; r < world; ++r) {
    for (std::int64_t i = 0; i < counts[static_cast<std::size_t>(r)]; ++i) {
      CHECK(recv[static_cast<std::size_t>(displs[static_cast<std::size_t>(r)] + i)] ==
            static_cast<float>(100 * r + i));
    }
  }
  CHECK(c.stats().allgather.calls == 1);
  CHECK(c.stats().allgather.bytes == 4 * (me + 2));
  // Sync timing ran its barrier (a count: MPI_Wtime can be too coarse to
  // see a barrier's time on one host).
  CHECK(c.stats().allgather.syncs == 1);

  std::int64_t token = me == world - 1 ? 12345 : -1;
  c.broadcast(&token, sizeof(token), world - 1);
  CHECK(token == 12345);
  CHECK(c.stats().broadcast.calls == 1);
  CHECK(c.stats().broadcast.syncs == 0);  // off again
}

TEST_CASE("MpiCommunicator: allgatherv with the send buffer at its place in recv (in place)") {
  // What a rank holding the whole vocabulary would pass; MPI forbids it as
  // an aliased send, so the communicator must use MPI_IN_PLACE.
  MpiCommunicator& c = comm();
  const int world = c.size();
  const int me = c.rank();
  std::vector<std::int64_t> counts(static_cast<std::size_t>(world), 3), displs;
  for (int r = 0; r < world; ++r) displs.push_back(3 * r);
  std::vector<float> buf(static_cast<std::size_t>(3 * world), -1.0f);
  for (int i = 0; i < 3; ++i) buf[static_cast<std::size_t>(3 * me + i)] = static_cast<float>(10 * me + i);
  c.allgatherv(buf.data() + 3 * me, buf.data(), counts, displs);
  for (int r = 0; r < world; ++r) {
    for (int i = 0; i < 3; ++i) CHECK(buf[static_cast<std::size_t>(3 * r + i)] == static_cast<float>(10 * r + i));
  }
}

TEST_CASE("MpiCommunicator: non-blocking allreduces in flight together, then waited for") {
  MpiCommunicator& c = comm();
  const int world = c.size();
  const int me = c.rank();
  // Three pieces of one buffer, of uneven sizes, against one blocking
  // allreduce of a copy of the whole.
  const std::vector<std::int64_t> cuts = {0, 333, 334, 1000};
  std::vector<float> x(1000);
  for (std::size_t i = 0; i < x.size(); ++i) {
    x[i] = std::ldexp(1.0f + 0.001f * static_cast<float>(i), me * 7) / 3.0f;
  }
  std::vector<float> blocking = x;
  c.allreduce_sum(blocking.data(), static_cast<std::int64_t>(blocking.size()));

  c.reset_stats();
  std::vector<Communicator::Request> requests;
  for (std::size_t j = 0; j + 1 < cuts.size(); ++j) {
    requests.push_back(c.start_allreduce_sum(x.data() + cuts[j], cuts[j + 1] - cuts[j]));
    c.progress();
  }
  CHECK(c.outstanding() == 3);
  for (const Communicator::Request& r : requests) c.wait(r);
  CHECK(c.outstanding() == 0);

  const std::vector<std::uint64_t> bits = gather(bits_of(x));
  CHECK(all_equal(bits));
  // Two ranks' sum has one rounding, whatever the algorithm; more ranks'
  // order may depend on the message size.
  for (std::size_t i = 0; i < x.size(); ++i) {
    CHECK(std::fabs(x[i] - blocking[i]) <= 1e-6f * std::fabs(blocking[i]));
  }
  if (world <= 2) CHECK(x == blocking);
  MESSAGE(at_rank() << ": non-blocking pieces " << std::string(x == blocking ? "match" : "differ from")
                    << " the blocking allreduce bit for bit");

  const MpiCommunicator::Stats& st = c.stats();
  CHECK(st.iallreduce.calls == 3);
  CHECK(st.iallreduce.bytes == 4000);
  CHECK(st.iallreduce.start_seconds >= 0.0);
  CHECK(st.iallreduce.progress_seconds >= 0.0);
  CHECK(st.iallreduce.wait_seconds >= 0.0);
  CHECK(st.iallreduce.done_before_wait <= 3);
  CHECK(st.allreduce.calls == 0);  // the blocking counters are apart
  CHECK(st.total_seconds() >= st.iallreduce.seconds());

  // A request is waited for once; an unknown one is an error, locally,
  // even after a newer request has taken over its slot.
  CHECK_THROWS_AS(c.wait(requests[0]), std::invalid_argument);
  float one = 1.0f;
  const Communicator::Request newer = c.start_allreduce_sum(&one, 1);
  CHECK(newer.id != requests[0].id);
  CHECK_THROWS_AS(c.wait(requests[0]), std::invalid_argument);
  c.wait(newer);
  CHECK(one == static_cast<float>(world));
  CHECK_THROWS_AS(c.wait(Communicator::Request{}), std::invalid_argument);
  CHECK_THROWS_AS(c.wait(Communicator::Request{99}), std::invalid_argument);
}

// ===========================================================================
// A tiny random model
// ===========================================================================

namespace {

ModelConfig tiny_config(bool tied) {
  ModelConfig c;
  c.vocab_size = 40;
  c.hidden_size = 64;
  c.intermediate_size = 128;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 32;
  c.max_position_embeddings = 32;
  c.rms_norm_eps = 1e-5f;
  c.rope_theta = 10000.0f;
  c.tie_word_embeddings = tied;
  c.model_type = "llama";
  return c;
}

/// The same random weights on every rank (fixed seeds), rounded to bf16.
Weights tiny_weights(const ModelConfig& c) {
  const std::int64_t h = c.hidden_size;
  std::vector<std::pair<std::string, Shape>> shapes;
  shapes.emplace_back("model.embed_tokens.weight", Shape{c.vocab_size, h});
  for (std::int64_t i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    shapes.emplace_back(p + "input_layernorm.weight", Shape{h});
    shapes.emplace_back(p + "self_attn.q_proj.weight", Shape{c.q_dim(), h});
    shapes.emplace_back(p + "self_attn.k_proj.weight", Shape{c.kv_dim(), h});
    shapes.emplace_back(p + "self_attn.v_proj.weight", Shape{c.kv_dim(), h});
    shapes.emplace_back(p + "self_attn.o_proj.weight", Shape{h, c.q_dim()});
    shapes.emplace_back(p + "post_attention_layernorm.weight", Shape{h});
    shapes.emplace_back(p + "mlp.gate_proj.weight", Shape{c.intermediate_size, h});
    shapes.emplace_back(p + "mlp.up_proj.weight", Shape{c.intermediate_size, h});
    shapes.emplace_back(p + "mlp.down_proj.weight", Shape{h, c.intermediate_size});
  }
  shapes.emplace_back("model.norm.weight", Shape{h});
  if (!c.tie_word_embeddings) shapes.emplace_back("lm_head.weight", Shape{c.vocab_size, h});
  Weights w;
  std::uint64_t seed = 11;
  for (const auto& [name, shape] : shapes) {
    ++seed;
    if (shape.ndim() == 1) {
      w.insert(name, random_tensor_uniform(shape, seed, 0.8f, 1.2f));
      continue;
    }
    Tensor t = random_tensor(shape, seed);
    if (name != "model.embed_tokens.weight") {
      const float scale = 1.0f / std::sqrt(static_cast<float>(shape[1]));
      for (std::int64_t i = 0; i < t.numel(); ++i) t.f32()[i] *= scale;
    }
    w.insert(name, convert_to_f32(convert_to_bf16(t)));
  }
  return w;
}

}  // namespace

TEST_CASE("MPI tensor parallel: the tiny model matches the single-process model on every rank") {
  const std::vector<std::int32_t> prompt = {3, 17, 5, 29, 11, 0, 38};
  for (const bool tied : {true, false}) {
    for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
      const ModelConfig c = tiny_config(tied);
      const Weights full = tiny_weights(c);
      Model single(c, converted(full, c, dtype), 32);
      const RankShard shard = plan_tensor_parallel(c, comm().size())[static_cast<std::size_t>(comm().rank())];
      Model tp(c, converted_shard(full, c, shard, dtype), 32, comm());

      std::vector<std::vector<float>> got, want;
      std::span<const float> a = tp.forward(prompt, 0);
      std::span<const float> b = single.forward(prompt, 0);
      got.emplace_back(a.begin(), a.end());
      want.emplace_back(b.begin(), b.end());
      for (int step = 0; step < 6; ++step) {
        const std::int32_t next = argmax_of(a);
        const std::int32_t expected_next = argmax_of(b);
        CHECK(next == expected_next);
        a = tp.forward(std::span(&next, 1), tp.kv_cache().seq_len());
        b = single.forward(std::span(&expected_next, 1), single.kv_cache().seq_len());
        got.emplace_back(a.begin(), a.end());
        want.emplace_back(b.begin(), b.end());
      }
      std::uint64_t h = 0;
      for (const auto& row : got) h = h * 31 + bits_of(row);
      const std::vector<std::uint64_t> all = gather(h);

      const std::string label = at_rank() + " " + dtype_name(dtype) + (tied ? " tied" : " untied");
      CHECK_MESSAGE(all_equal(all), label << ": ranks disagree on the logits");
      CHECK(tp.kv_cache().n_kv_heads() == shard.kv_heads.size());
      for (std::size_t s = 0; s < got.size(); ++s) {
        assert_allclose(got[s], want[s], tol::kMatmul, label + " step " + std::to_string(s));
      }
    }
  }
}

TEST_CASE("MPI overlap: the tiny model with K in {2, 3, 7} matches the non-overlapped model") {
  const std::vector<std::int32_t> prompt = {3, 17, 5, 29, 11, 0, 38};
  constexpr int kSteps = 6;
  int bitwise = 0, compared = 0;
  for (const DType dtype : {DType::F32, DType::BF16, DType::Q8_0}) {
    const ModelConfig c = tiny_config(true);
    const Weights full = tiny_weights(c);
    const RankShard shard = plan_tensor_parallel(c, comm().size())[static_cast<std::size_t>(comm().rank())];
    // Each model's logits at every step, greedy from its own logits.
    const auto run = [&](int k) {
      Model m(c, converted_shard(full, c, shard, dtype), 32, comm());
      m.set_overlap_chunks(k);
      std::vector<std::vector<float>> steps;
      std::span<const float> logits = m.forward(prompt, 0);
      steps.emplace_back(logits.begin(), logits.end());
      for (int s = 0; s < kSteps; ++s) {
        const std::int32_t next = argmax_of(logits);
        logits = m.forward(std::span(&next, 1), m.kv_cache().seq_len());
        steps.emplace_back(logits.begin(), logits.end());
      }
      return steps;
    };
    const std::vector<std::vector<float>> off = run(1);
    for (const int k : {2, 3, 7}) {
      comm().reset_stats();
      const std::vector<std::vector<float>> on = run(k);
      const MpiCommunicator::Stats st = comm().stats();
      std::uint64_t h = 0;
      for (const auto& row : on) h = h * 31 + bits_of(row);
      const std::vector<std::uint64_t> all = gather(h);

      const std::string label = at_rank() + " " + dtype_name(dtype) + " K " + std::to_string(k);
      CHECK_MESSAGE(all_equal(all), label << ": ranks disagree on the logits");
      // 2 projections x 2 layers x K chunks, for the prefill and each step;
      // no blocking allreduce at all.
      CHECK(st.iallreduce.calls == 4 * k * (1 + kSteps));
      CHECK(st.allreduce.calls == 0);
      CHECK(comm().outstanding() == 0);
      REQUIRE(on.size() == off.size());
      for (std::size_t s = 0; s < on.size(); ++s) {
        assert_allclose(on[s], off[s], tol::kMatmul, label + " step " + std::to_string(s));
        CHECK(argmax_of(on[s]) == argmax_of(off[s]));
      }
      ++compared;
      if (on == off) ++bitwise;
    }
  }
  MESSAGE(at_rank() << ": overlap vs off, " << bitwise << " of " << compared
                    << " runs bit-identical (a prefill's row chunks may round differently)");
}

// ===========================================================================
// SmolLM2-135M against the oracle
// ===========================================================================

namespace {

void check_smollm2(const Format& format) {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE((oracle_workload_files(format)));
  Model model = smollm2_rank(format, comm());
  const RankResults results = run_oracle_workload(model, format);
  const std::vector<std::uint64_t> prints = gather(fingerprint(results));
  CHECK_MESSAGE(all_equal(prints), at_rank() << ": ranks disagree on the replicated state");
  check_rank_results(results, format, "MPI " + at_rank());
}

}  // namespace

TEST_CASE("MPI SmolLM2 f32: every hidden state, the logits, greedy ids and the KV cache") {
  check_smollm2(kF32);
}

TEST_CASE("MPI SmolLM2 f32 with overlap (K 7): every hidden state, the logits, greedy ids") {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE((oracle_workload_files(kF32)));
  Model model = smollm2_rank(kF32, comm());
  // 576 features are 72 granules of 8 and the prompts 5-15 rows: every
  // pass cuts 7 uneven chunks, or one per row.
  model.set_overlap_chunks(7);
  comm().reset_stats();
  const RankResults results = run_oracle_workload(model, kF32);
  const MpiCommunicator::Stats st = comm().stats();
  const std::vector<std::uint64_t> prints = gather(fingerprint(results));
  CHECK_MESSAGE(all_equal(prints), at_rank() << ": ranks disagree on the replicated state");
  CHECK(st.allreduce.calls == 0);
  CHECK(st.iallreduce.calls > 0);
  CHECK(comm().outstanding() == 0);
  check_rank_results(results, kF32, "MPI overlap 7 " + at_rank());
  MESSAGE(at_rank() << ": " << st.iallreduce.calls << " non-blocking allreduces, "
                    << st.iallreduce.done_before_wait << " complete before their wait(), "
                    << st.iallreduce.wait_seconds << " s in wait(), "
                    << st.iallreduce.start_seconds + st.iallreduce.progress_seconds
                    << " s starting and testing");
}

TEST_CASE("MPI SmolLM2 bf16: the fp32 oracle, id for id") { check_smollm2(kBf16); }

TEST_CASE("MPI SmolLM2 q8_0: its own oracle, id for id") { check_smollm2(kQ8_0); }

TEST_CASE("MPI SmolLM2: from_dir(..., comm) loads exactly the in-memory shard") {
  if (skip_without_checkpoint()) return;
  MINILLM_SKIP_WITHOUT_ORACLE({prompt_file(2, "input_ids", "model")});
  const std::vector<std::int32_t> ids = prompt_ids(2, "model");
  for (const Format* format : {&kBf16, &kQ8_0}) {
    Model loaded = Model::from_dir(models_dir() / kModel, 32, format->dtype, comm());
    const std::span<const float> a = loaded.forward(ids, 0);
    const std::vector<float> from_dir(a.begin(), a.end());
    Model built = smollm2_rank(*format, comm(), 32);
    const std::span<const float> b = built.forward(ids, 0);
    CHECK_MESSAGE(std::equal(b.begin(), b.end(), from_dir.begin(), from_dir.end()),
                  format->name << " " << at_rank());
    CHECK(loaded.shard() == built.shard());
    CHECK(loaded.communicator() == &comm());
  }
}

// ===========================================================================
// The Q8_0 quality budget, tensor-parallel (release only)
// ===========================================================================

namespace {

struct KlSet {
  double sum = 0.0;
  std::int64_t positions = 0;
  std::int64_t top1_agree = 0;
  double mean() const { return positions > 0 ? sum / static_cast<double>(positions) : 0.0; }
};

/// Teacher-forced post-final-norm hidden states of every position of `ids`.
Tensor final_hidden_states(Model& model, std::span<const std::int32_t> ids) {
  const std::int64_t final_index = model.config().num_hidden_layers;
  Tensor out;
  model.reset();
  model.set_hidden_state_hook([&](std::int64_t index, const Tensor& hidden) {
    if (index == final_index) out = hidden.copy_contiguous();
  });
  model.forward(ids, 0);
  model.set_hidden_state_hook({});
  return out;
}

/// KL(fp32 || Q8_0) of every position, from final hidden states times each
/// engine's whole LM head, as tests/model computes it.
void add_kl(const Tensor& hf, const Tensor& hq, const Tensor& f32_head, const Tensor& q8_head,
            KlSet& set) {
  const std::int64_t vocab = f32_head.dim(0);
  const std::int64_t n = hf.dim(0);
  constexpr std::int64_t kChunk = 32;
  Tensor lf = Tensor::zeros(Shape{kChunk, vocab});
  Tensor lq = Tensor::zeros(Shape{kChunk, vocab});
  for (std::int64_t r0 = 0; r0 < n; r0 += kChunk) {
    const std::int64_t rows = std::min(kChunk, n - r0);
    Tensor out_f = lf.slice(0, 0, rows);
    Tensor out_q = lq.slice(0, 0, rows);
    ops::matmul(hf.slice(0, r0, rows), f32_head, out_f);
    ops::matmul(hq.slice(0, r0, rows), q8_head, out_q);
    for (std::int64_t r = 0; r < rows; ++r) {
      const std::span<const float> pf(lf.f32() + r * vocab, static_cast<std::size_t>(vocab));
      const std::span<const float> pq(lq.f32() + r * vocab, static_cast<std::size_t>(vocab));
      set.sum += kl_divergence(pf, pq);
      set.top1_agree += argmax_of(pf) == argmax_of(pq) ? 1 : 0;
      ++set.positions;
    }
  }
}

}  // namespace

TEST_CASE("MPI SmolLM2 q8_0: KL from the fp32 engine stays within the format's budget" *
          doctest::skip(!kRelease)) {
  if (skip_without_checkpoint()) return;
  std::vector<std::string> needed;
  for (int p = 0; p < kPrompts; ++p) {
    needed.push_back(prompt_file(p, "input_ids", "model"));
    needed.push_back(prompt_file(p, "greedy_ids", "model"));
  }
  MINILLM_SKIP_WITHOUT_ORACLE((needed));
  constexpr std::int64_t kLongest = 512;
  const ModelConfig& cfg = smollm2_config();
  Model q8 = smollm2_rank(kQ8_0, comm(), kLongest);
  // Rank 0 alone runs the single-process fp32 engine and does the sums. The
  // LM heads are the whole tied embedding in each format.
  const bool root = comm().rank() == 0;
  std::optional<Model> f32;
  Tensor f32_head, q8_head;
  if (root) {
    f32.emplace(cfg, smollm2_weights(), kLongest);
    f32_head = smollm2_weights().get("model.embed_tokens.weight");
    q8_head = quantize_q8_0(f32_head);
  }

  KlSet oracle, prose, code;
  const auto run = [&](std::span<const std::int32_t> ids, KlSet& set) {
    const Tensor hq = final_hidden_states(q8, ids);  // collective
    if (!root) return;
    const Tensor hf = final_hidden_states(*f32, ids);
    add_kl(hf, hq, f32_head, q8_head, set);
  };
  for (int p = 0; p < kPrompts; ++p) {
    std::vector<std::int32_t> ids = prompt_ids(p, "model");
    const std::vector<std::int32_t> greedy_ids =
        oracle_npy(prompt_file(p, "greedy_ids", "model")).as_i32_narrowing();
    ids.insert(ids.end(), greedy_ids.begin(), greedy_ids.end());
    run(ids, oracle);
  }
  for (const q8_0_eval::Sequence& seq : q8_0_eval::kSequences) {
    run(seq.ids, seq.set == "code" ? code : prose);
  }
  if (!root) return;

  struct Row {
    std::string name;
    const KlSet& set;
    double budget;
  };
  const tol::KlBudget& budget = tol::kQ8_0KlMean;
  for (const Row& r : {Row{"oracle prompts + continuations", oracle, budget.oracle_prompts},
                       Row{"prose", prose, budget.prose}, Row{"code", code, budget.code}}) {
    MESSAGE("tensor-parallel q8_0 (" << comm().size() << " ranks) vs f32, " << r.name << ": "
                                     << r.set.positions << " positions, KL mean " << r.set.mean()
                                     << " (budget " << r.budget << "), top-1 agreement "
                                     << 100.0 * static_cast<double>(r.set.top1_agree) /
                                            static_cast<double>(r.set.positions)
                                     << "%");
    CHECK(r.set.mean() <= r.budget);
  }
  CHECK(oracle.positions == 218);
  CHECK(prose.positions == 1060);
  CHECK(code.positions == 2748);
}
