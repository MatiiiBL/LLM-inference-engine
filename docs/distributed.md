# Distributed inference with MPI

minillm can split one model across MPI ranks with Megatron-style tensor
parallelism. Every rank holds a slice of every layer, and the ranks
exchange partial sums twice per layer with `MPI_Allreduce`. The result
matches the single-process engine to within floating-point summation
order: the same greedy tokens, logits inside the single-process tolerance,
and a `q8_0` KL divergence within 2e-8 nats of the single-process one.

**This was measured on one laptop, not a cluster.** The machine is an Apple
M4 with 4 performance cores, 6 efficiency cores and 16 GB of memory. All
ranks run on that one machine, and Open MPI 5.0.11 moves data between
them through shared memory. There is no network, no InfiniBand and no
second node. The scaling numbers below therefore measure how well tensor
parallelism splits the work, and what the MPI layer costs, on a memory
system the ranks share. They do not measure what it would do across nodes.
[A model of the cluster case](#what-a-cluster-would-change) is at the end,
labelled as a model.

In short:

- **Correct.** At 1, 2 and 4 ranks in f32, bf16 and q8_0 (and at 3 ranks
  in q8_0), the split model produces the PyTorch oracle's greedy tokens, id
  for id. Its error against the oracle is the size of the single-process
  engine's: splitting changes only the order of the additions.
- **Communication is cheap here; memory bandwidth is not.** On shared
  memory a decode-sized allreduce (2.3 KB) takes 0.6-4.8 us, so a token's
  60 of them cost 2.5% of its time at 4 ranks. Decode still stops at about
  1.4x (245 tok/s at 3-4 ranks, against 175 for one process). Every rank
  reads its weights from the same memory, and together they top out near
  65 GB/s. Threads in one process hit the same wall. Prefill, which is
  compute-bound, reaches 2.5x at 4 ranks.
- **Except at 3 ranks, where the head split is exact, waiting for the
  slowest rank costs more than the transfer, and the weight split
  predicts most of it.** At 2 ranks the uneven 3 + 6 split leaves the
  lighter rank waiting 0.61 ms per token (0.54 ms predicted from the
  weights each rank reads); at 3 ranks no rank waits more than 0.08 ms.
- **Overlapping the allreduces with compute (`MPI_Iallreduce`, in K
  chunks) did not help.** At 2 ranks each step up in K was slower (0.91x
  at K 8). The transfer it can hide is small, and Open MPI makes no
  progress between MPI calls. Every extra message pays the fixed
  per-message cost.
- **A synchronous program on a shared machine pays for every stray
  process.** At 8 ranks the median run is a third slower than the best,
  and from 3 ranks on the slowest tenth of runs fall to 0.4-0.6 of it.
- **On a cluster** (a model, not a measurement), tensor-parallel decode of
  this 135M model would stop at about 4x by 8 nodes on a fast network
  (2 us, 25 GB/s), and below 2x on a slow one. The same model of an
  8B-class model on the fast network stays above 80% efficiency to 32
  nodes.

- **Pipeline parallelism** (whole layers per stage, [pipeline.md](pipeline.md))
  does not speed up a single sequence here. In decode the stages run one
  after another, so 1 x 2 runs at 0.98x of one process and 1 x 4 at
  0.83x. Prefill micro-batches recover part of that (1 x 4: 394 -> 758
  tok/s at M = 16), but TP alone is faster at every rank count (4 x 1:
  1658). What PP buys is memory per rank, and the logits broadcast it
  needs costs 0.2-0.4% of a token ([details](#pipeline-parallelism-and-tp-x-pp)).

## How the model is split

SmolLM2-135M has 30 layers, a 576-wide residual stream, 9 query heads that
share 3 KV heads (grouped-query attention, 3 query heads per KV head), a
1536-wide MLP and a 49152-token vocabulary. Each layer is split the way
Megatron-LM splits a transformer block (Shoeybi et al. 2019, section 3):

| Weight | Split | What a rank computes |
| --- | --- | --- |
| `q_proj`, `k_proj`, `v_proj` | by output row (column-parallel) | its query heads and the KV heads they read |
| attention | none: heads are independent | attention for its own heads, over its own slice of the KV cache |
| `o_proj` | by input column (row-parallel) | a partial sum of the full `[n, 576]` output, completed by **allreduce 1** |
| `gate_proj`, `up_proj` | by output row | its slice of the MLP features |
| `down_proj` | by input column | a partial sum, completed by **allreduce 2** |
| LM head (tied to the embedding) | by vocabulary row | its slice of the logits, assembled by one **allgather** |
| embedding, norms, residual stream | replicated | the same values on every rank |

A forward pass over `n` tokens therefore costs 60 allreduces of `n x 576`
floats and one allgather of 49152 floats. In decode, `n = 1`, so each
allreduce carries 2.3 KB and a token costs 60 of them. In a 128-token
prefill each allreduce carries 295 KB. The KV cache is sharded by head,
because a rank caches only the KV heads its query heads read. Nothing in
the model code knows about MPI. The forward pass calls a small
`Communicator` interface ([`parallel.h`](../include/minillm/parallel.h))
that has three implementations:

- `MpiCommunicator` ([`mpi_communicator.h`](../include/minillm/mpi_communicator.h)),
  built with `-DMINILLM_MPI=ON`;
- a test-only implementation that runs the ranks as threads of one process
  ([`tests/parallel/thread_group.h`](../tests/parallel/thread_group.h)), so
  the sharding is tested in every build, including the sanitizer builds;
- none at all, for the unchanged single-process path.

### Uneven heads: a planner, not a divisibility rule

Nine query heads over 3 KV heads do not divide evenly by 2 or 4 ranks.
vLLM and Megatron-LM handle this by requiring the head counts to be
divisible by the parallel degree. minillm's planner
(`plan_tensor_parallel`) handles it instead. It assigns each rank a
contiguous range of query heads under one constraint: **every KV head a
rank touches must serve the same number of that rank's query heads**. That
constraint keeps each rank's shard a valid grouped-query attention layer,
so the unchanged attention kernel runs on it. Where a group of query heads
is split across ranks, its KV head is replicated on each of them. A small dynamic
program picks, among the valid partitions, the one that minimises the
largest per-rank cost, with cost = query heads + KV heads, and breaks ties
by total cost:

| Ranks | Rank 0 | Rank 1 | Rank 2 | Rank 3 | Largest attention share |
| --- | --- | --- | --- | --- | --- |
| 2 | q 0-2, kv 0 | q 3-8, kv 1-2 | | | 6 of 9 query heads |
| 3 | q 0-2, kv 0 | q 3-5, kv 1 | q 6-8, kv 2 | | 3 of 9 |
| 4 | q 0, kv 0 | q 1-2, kv 0 | q 3-5, kv 1 | q 6-8, kv 2 | 3 of 9 |

At 2 ranks, 3 + 6 is the only valid split. A 4 + 5 split would give some
rank a KV head serving 3 of its query heads and another serving 1 or 2,
which is no longer a single grouped-query layer. So the attention block, a
quarter of each layer's weights, gets at most a 1.5x speedup at 2 ranks.
The busiest rank reads 53.3% of the weights a decode step reads, so if
time follows the weights read, the whole step cannot go faster than 1.88x. The MLP splits evenly
in 32-feature granules (768 + 768, 512 x 3, 384 x 4). The granule matches
the `q8_0` block size, so a shard of a quantized checkpoint is the same
bytes as quantizing the shard. The vocabulary splits evenly. Each block
ends in an allreduce, so imbalance inside a block cannot be traded against
another block: a rank that finishes attention early waits.

### Bit-identical replicas

The residual stream is replicated, so every rank must compute the same
bits, or the replicas drift apart. `MPI_Allreduce` gives every rank the
same result for a given call, and the rest of the forward pass is the same
deterministic code on the same inputs. The `minillm-mpi` CLI also
broadcasts rank 0's choice of each next token. Every rank therefore feeds
the same token and stops at the same end-of-sequence even if their logits
ever differed, so a divergence cannot leave some ranks waiting in a
collective. The CLI does not detect a divergence; the tests do. They
compare a hash of every rank's hidden states (all 31), logits and greedy
tokens across ranks. A rank's KV cache holds only its own KV heads, so it
is checked per rank instead, against the single-process cache or the
oracle's keys and values.

## Correctness

The oracle is the same PyTorch fp32 golden data the single-process engine
is tested against, with no new reference.

- **Ranks as threads** (`tests/parallel/`, runs in every build, ASan and
  TSan included):
  - a tiny random model, tied and untied, in f32, bf16 and q8_0, at 1-4
    ranks, must match the single-process model;
  - SmolLM2-135M f32 at 2 and 4 ranks must match the oracle's 31 hidden
    states, logits and 64 greedy tokens per prompt. Under ASan and TSan
    that is cut to the longest prompt and 16 tokens, and the TSan build
    runs only the 2-rank case;
  - q8_0 at 3 ranks must match the q8_0 oracle (not under TSan);
  - the planner and the weight slicing have unit tests.
- **Real MPI** (`tests/mpi/`, ctest `mpi_np1`, `mpi_np2`, `mpi_np4`, each
  `mpiexec -n N test_mpi`):
  - the collectives, including uneven allgathers;
  - tensor-parallel SmolLM2-135M in f32, bf16 and q8_0 against the oracle,
    at each of the 3 rank counts;
  - the KV cache contents of layers 0 and 15 against the oracle's keys and
    values, sliced to each rank's heads;
  - `Model::from_dir` with a communicator equal to sharding in memory;
  - in release builds, the q8_0 KL gate with the 30 layers run
    tensor-parallel. As in `tests/model`, rank 0 applies the whole LM head
    to the final hidden states, so the split LM head is covered by the
    oracle logit checks instead.

Results from the release build. Tolerance use is the worst error, over
the 3 oracle prompts, as a share of the tolerance the single-process engine
is held to against torch (`tests/common/tolerances.h`):

| Check | f32, 2 ranks | f32, 4 ranks | q8_0, 3 ranks |
| --- | --- | --- | --- |
| Greedy tokens, 3 prompts x 64 tokens | identical to the oracle | identical | identical (q8_0 oracle) |
| Worst hidden state (of 31) | 38.7% of tolerance | 34.2% | 10.2% |
| Logits: worst max abs error; worst tolerance use | 4.7e-5; 11.5% | 5.3e-5; 12.4% | 6.0e-5; 14.0% |
| Replicated state across ranks | bit-identical | bit-identical | bit-identical |

The two worsts in a logits cell can come from different prompts: at 4
ranks, 5.3e-5 is on p0 and 12.4% on p2 (a 4.8e-5 error). That is with
ranks as threads. Over real MPI the same checks run at 1, 2 and 4 ranks in
f32, bf16 and q8_0, and also pass. The single-process f32 engine's own
worst logit error is 4.6e-5 (10.1% of the tolerance), so splitting the
model adds no error worth the name. What it changes is the order of the
additions inside the two reductions per layer. Nothing checks f32 or bf16
at 3 ranks, or any format beyond 4 ranks, against the oracle; the study
below times bf16 at 3 and 8 ranks.

The q8_0 KL gate agrees with the single-process engine's to within 2e-8
nats (about 1e-5 relative, the summation order), with identical top-1
agreement. Those values are 7.71e-3, 2.89e-3 and 1.86e-3 nats
per position on the oracle prompts, a prose corpus and a code corpus, with
top-1 agreement of 97.7%, 97.2% and 98.6%. The `minillm-mpi` CLI at 4
ranks prints the same continuation as the single-process `minillm` for the
same prompt (ctest `mpi_cli`, on two prompts).

## Performance study

### Method

- **One `mpirun` per measurement.** Each is a run of `minillm_mpi_bench`
  from the release build. A run times a 128-token prefill and 64 greedy
  decode steps, 5 times after a warmup, with every rank using 1 kernel
  thread unless stated otherwise.
- **Timers.** Wall time is the slowest rank's, between two barriers. Time
  inside collectives comes from `MpiCommunicator`'s `MPI_Wtime` counters,
  and is checked against a PMPI profiling layer at the end.
- **Interleaving and repeats.** The study ran three times, 18:53-19:22.
  Within each run, configurations were interleaved round by round inside
  each section (`bench/mpi/run_study.sh`: allreduce, strong, sync, weak,
  formats and PMPI, in that order, under somewhat different background
  load). That gives 45 repetitions per configuration. The speedup and
  breakdown tables compare only configurations from the same section.
- **A loaded machine.** It was shared with other work: the median 1-minute
  load average during the runs was 7.7, which includes the study's own
  ranks. Every rank ran at `nice -n 15`, so jobs at normal priority could
  take its core first.
- **Two statistics per configuration.**
  - The *best repetition* is the least disturbed. It is what the
    configuration can do, and speedups are best over best.
  - The *median* is what the configuration did amid the noise.

  The gap between the two is itself a result: see
  [Noise](#noise-a-synchronous-program-on-a-shared-machine).

### Strong scaling: the whole model, more ranks

![Strong scaling](figures/strong_scaling.svg)

| Configuration | Decode tok/s (best) | Speedup | Median | Prefill tok/s (best) | Speedup | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 process, 1 thread | 175 | 1.00x | 158 | 505 | 1.00x | 469 |
| 1 rank (MPI, no peers) | 175 | 1.00x | 162 | 510 | 1.01x | 474 |
| 2 ranks | 231 | 1.32x | 213 | 823 | 1.63x | 726 |
| 3 ranks | 245 | 1.40x | 226 | 1149 | 2.28x | 981 |
| 4 ranks | 242 | 1.38x | 217 | 1253 | 2.48x | 958 |
| 8 ranks | 201 | 1.14x | 132 | 1159 | 2.30x | 960 |
| 1 process, 2 threads | 218 | 1.24x | 192 | 848 | 1.68x | 687 |
| 1 process, 4 threads | 235 | 1.34x | 193 | 1389 | 2.75x | 1075 |
| 2 ranks x 2 threads | 240 | 1.37x | 206 | 1305 | 2.59x | 929 |

**Decode stops at about 1.4x, and that is the memory system, not MPI.** A
decode step reads every weight once to produce one token. At 3 or 4 ranks
that is 269 MB in about 4.1 ms, roughly 65 GB/s across the ranks. The
weight formats show the same ceiling in their own units:

| Ranks | f32 decode tok/s | bf16 | q8_0 | f32 weight reads | bf16 | q8_0 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 91 | 177 | 130 | 49 GB/s | 48 GB/s | 19 GB/s |
| 2 | 124 (1.36x) | 231 (1.30x) | 223 (1.72x) | 67 GB/s | 62 GB/s | 32 GB/s |
| 4 | 125 (1.37x) | 234 (1.32x) | 329 (2.53x) | 67 GB/s | 63 GB/s | 47 GB/s |

- f32 and bf16 reach about 65 GB/s at 2 ranks, and more ranks add nothing.
  That is roughly half the M4's nominal 120 GB/s, under this load.
- q8_0 is compute-bound on one core: unpacking 8-bit blocks costs more than
  reading them. So it scales further: 2.53x at 4 ranks, where it reads
  47 GB/s, still below the 62-67 GB/s the other formats reach. That best
  repetition is an outlier, though: the next best of 45 is 2.08x. The
  study did not run q8_0 past 4 ranks. The top repetitions of f32 and bf16,
  by contrast, cluster within 1-2%.
- These are the formats section's own interleaved runs, so bf16 differs
  from the strong-scaling table by up to about 3% (234 vs 242 tok/s at 4
  ranks).
- Threads in one process hit the same ceiling: 4 threads reach 1.34x,
  against 1.38x for 4 ranks.
- On one machine, tensor parallelism and threading are two ways of
  dividing the same memory bandwidth. On a cluster, each node would add its
  own.

**Prefill is compute-bound and scales further:** 2.48x at 4 ranks, against
2.75x for 4 threads in one process. Three things cost the ranks the rest:

- The attention plan at 4 ranks gives the busiest rank 3 of 9 heads, a 3x
  speedup on that part, not 4x, so the others wait for it at each
  allreduce: 0.059 ms of a 0.889 ms prefill token (7%) in the barrier mode
  below.
- The allreduce transfer itself: 0.023 ms (3%).
- Every rank repeats the replicated work: the norms, the residual adds, and
  the embedding row.

**8 ranks is slower than 4**, and its median decode rate is slower than
one process. The M4 has 4 performance cores, so at least 4 of the 8 ranks
run on efficiency cores at any moment, and at every allreduce the others
wait for them.

### Where the time goes

![Communication vs compute](figures/breakdown.svg)

For this breakdown each collective is preceded by a timed `MPI_Barrier`
(`--sync-timing`), which separates waiting for the slowest rank from the
transfer itself. The barrier's own latency is measured idle in every run
(0.14-1.3 us) and shown apart, as the instrument's cost. The table shows
the least-disturbed repetition, per token (ms, mean over ranks):

| Phase | Ranks | Compute | Allreduce transfer | Waiting for slowest rank | Logits allgather | Communication share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| decode | 2 | 4.11 | 0.046 | 0.322 | 0.012 | 8% |
| decode | 3 | 4.03 | 0.120 | 0.048 | 0.021 | 4% |
| decode | 4 | 3.95 | 0.109 | 0.189 | 0.029 | 8% |
| decode | 8 | 4.41 | 0.360 | 1.685 | 0.060 | 32% |
| prefill | 2 | 1.10 | 0.010 | 0.103 | 0.000 | 9% |
| prefill | 3 | 1.02 | 0.025 | 0.005 | 0.000 | 3% |
| prefill | 4 | 0.81 | 0.023 | 0.059 | 0.000 | 9% |
| prefill | 8 | 0.73 | 0.057 | 0.189 | 0.001 | 25% |

- **The transfer is cheap.** At 4 ranks a decode token's 60 allreduces
  take 0.11 ms in total, 2.5% of the token.
- **Compute does not shrink past 2 ranks** (4.1 to 3.95 ms). This is the
  bandwidth ceiling above, seen from inside one rank.
- **Where the split is uneven (2 and 4 ranks) or ranks land on efficiency
  cores (8), waiting costs more than the transfer, and the weight split
  predicts most of it.** The table's waiting column is the mean over
  ranks, which hides who waits:
  - At 2 ranks, the 3 + 6 head split gives one rank 53.3% of the weights
    and the other 46.7%. The heavy rank computes for 4.40 ms per token, so
    the light rank should finish 12.3% earlier, 0.54 ms. It waits 0.61 ms
    per token and the heavy rank 0.03 ms; 0.32 ms is their mean.
  - At 3 ranks the split is exact (3 + 3 + 3): no rank waits more than
    0.08 ms per token, and the transfer (0.12 ms) is the larger cost.
  - At 8 ranks the wait is mostly the efficiency cores.
- **Outside the barrier mode**, the median share of rank time spent inside
  collectives (transfer plus waiting) in the decode runs is 9%, 6%, 14% and
  40% at 2, 3, 4 and 8 ranks.

### The allreduce on its own: latency, bandwidth and the roofline

![Allreduce latency and roofline](figures/allreduce.svg)

An OSU-style sweep, `--mode allreduce`, runs `MPI_Allreduce` (sum, in
place) from 4 B to 64 MiB. For each size it takes the slowest rank's mean
per call, the minimum over 5 repetitions, and the median over the study's
runs. Bus bandwidth follows NCCL's convention: algbw x 2(p-1)/p, the
traffic per rank of a bandwidth-optimal allreduce. The dashed lines are a
two-parameter alpha-beta (Hockney) fit, t(n) = alpha + n x beta: alpha is
the median time of messages up to 256 B, and beta the slope over messages
of 1 MiB and more.

| Ranks | alpha | 1/beta | Decode message (2.3 KB, interpolated) | Prefill message (295 KB) |
| ---: | ---: | ---: | --- | --- |
| 2 | 0.15 us | 11.4 GB/s | 0.61 us, 3.8 GB/s bus | 19 us, 15.3 GB/s bus |
| 4 | 0.48 us | 3.7 GB/s | 2.0 us, 1.7 GB/s | 50 us, 8.9 GB/s |
| 8 | 1.27 us | 1.4 GB/s | 4.8 us, 0.84 GB/s | 118 us, 4.4 GB/s |

The sweep does not measure 2,304 B itself: the decode column is
interpolated (log-log) between the measured 2 KB and 4 KB points, each the
median over 9 runs of each run's best of 5.

The right panel is a roofline for communication. The x axis is message
size, which plays the part arithmetic intensity plays in a compute
roofline. The y axis is the achieved bus bandwidth, under two roofs:

- **Latency roof (dashed, drawn for 8 ranks only):** bus bytes / alpha,
  with alpha the median time of messages up to 256 B. Being a median, it is
  a typical floor, not a strict bound: the 8-rank sweep beats it at 4, 8
  and 32 B. The 2- and 4-rank series, whose alphas are smaller, lie above
  it for small messages.
- **Bandwidth roof (dotted, one per rank count):** each rank's memcpy rate
  with every rank copying at once, halved. Open MPI's shared-memory
  transport has no single-copy path on macOS (its XPMEM, CMA and KNEM
  components are Linux-only), so each byte is copied into a shared buffer
  and out again.

What the roofline shows:

- **Messages of 256 KB and more are bandwidth-bound.** They reach 63-97%
  of their bandwidth roof. At 4 MB (102-115%), and at 8 MB with 2 and 4
  ranks (about 107%), they exceed it. memcpy's rate falls off at a smaller
  message size than the allreduce's, since each copy touches source and
  destination, twice the message, on every rank at once; the allreduce's
  own memory footprint was not measured. The roof is therefore a guide,
  not a strict bound.
- **The decode allreduce, 2.3 KB, is dominated by a fixed per-message
  cost.** It reaches only 4-8% of the bandwidth roof and takes about 4x
  alpha. The time steps up 2.1-2.7x between 256 B and 512 B, probably a
  protocol or algorithm switch inside Open MPI (not identified here), and
  then grows only 14-25% from 1 KB to 2 KB. Halving its bytes (bf16
  partial sums) would cut each call by roughly 12-24%: a small saving on
  something that is 2.5% of a decode token at 4 ranks. Sending fewer
  messages, or hiding them behind compute, would do more.
- **The alpha-beta fit misses both ends.** It underestimates messages from
  512 B to 16 KB (the dashed lines run below the measurements there),
  because of that step, which neither alpha nor beta captures. From 64 KB
  to 8 MB it overestimates them, by up to 1.8x, because its beta comes from
  the largest, DRAM-sized messages, and these fit in cache. It matches
  again from 16 MB up.
- **The prefill message, 295 KB, is on the bandwidth side.**
- **On a network the boundary moves right.** It sits near alpha x
  bandwidth, which for 2 us and 25 GB/s is 50 KB, so a 2.3 KB message
  would be dominated by latency there too.

### Weak scaling: a model that grows with the ranks

![Weak scaling](figures/weak_scaling.svg)

`--mode synthetic` builds a random-weight Llama whose heads, MLP width and
vocabulary grow with the rank count. Every rank holds 4 query heads, 1 KV
head, 1024 MLP features and 8192 vocabulary rows; the model has 16 layers
and a 1024-wide residual stream. Each rank therefore reads the same 138 MB
of weights per decode step, and each allreduce message is the same size.

| Ranks | Decode ms/token (best) | Inside collectives | Efficiency, best (median) | Prefill ms/token (best) | Efficiency, best (median) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.95 | 0% | 1.00 | 1.06 | 1.00 |
| 2 | 5.42 | 9% | 0.73 (0.68) | 1.15 | 0.93 (0.82) |
| 4 | 9.93 | 12% | 0.40 (0.33) | 1.73 | 0.61 (0.45) |
| 8 | 22.4 | 26% | 0.18 (0.17) | 3.11 | 0.34 (0.33) |

Ideal weak scaling would hold the time per token flat. Here, from 2 ranks
on, decode time grows about in proportion to the total weights: x1.8 from
2 to 4 ranks, x2.3 from 4 to 8. By wall time, the ranks together read:

- 35 GB/s at 1 rank;
- 51 GB/s at 2;
- 56 GB/s at 4;
- 49 GB/s at 8.

Wall time includes the collectives (26% of rank time at 8 ranks).
Counting compute time only, the ranks read 56, 63 and 67 GB/s together at
2, 4 and 8: the same memory ceiling as before. That ceiling is the main
reason weak scaling on one node is not a measure of MPI: on a cluster,
every rank added brings its own memory channels. Prefill, which is compute-bound,
holds up better: 0.93 efficiency at 2 ranks.

Two parts of the work also grow with the rank count, on purpose:

- every rank keeps a replicated embedding, but reads only one row of it per
  token;
- the logits allgather and the argmax run over the whole vocabulary.

Both are included in the times.

### Noise: a synchronous program on a shared machine

Tensor parallelism is bulk-synchronous: a decode token has 61 points where
every rank waits for every other. A rank that the OS deschedules for a
millisecond stalls all of them. Decode tok/s over 45 repetitions:

| Configuration | Best | Median | 10th percentile | Median / best | 10th percentile / best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 process | 175 | 158 | 132 | 0.90 | 0.75 |
| 1 rank | 175 | 162 | 143 | 0.92 | 0.82 |
| 2 ranks | 231 | 213 | 185 | 0.92 | 0.80 |
| 3 ranks | 245 | 226 | 144 | 0.92 | 0.59 |
| 4 ranks | 242 | 217 | 129 | 0.90 | 0.53 |
| 8 ranks | 201 | 132 | 84 | 0.66 | 0.42 |

The median stays at 0.90-0.92 of the best up to 4 ranks and falls to 0.66
at 8. What grows from 3 ranks on is the slow tail. Individual runs at 3
and 4 ranks were bimodal: about 240 tok/s when the machine left them
alone, and about 130 tok/s when another job took a core. At 4 ranks the
repetitions under 180 tok/s ran at a median load average of 7.7, against
6.0 for the rest.

This is interference from other jobs on a shared machine, amplified the
way OS noise is in a bulk-synchronous program. On a cluster, exclusive
node allocation removes this kind of interference; core specialization
and rank pinning then reduce what remains, jitter from OS daemons and
interrupts. None of that was available here: the machine was shared, and
macOS supports neither pinning nor core reservation.

### Cross-check: a PMPI profiling layer

`minillm_mpi_bench_pmpi` is the same benchmark linked with
[`bench/mpi/pmpi_profile.cpp`](../bench/mpi/pmpi_profile.cpp). That file
defines `MPI_Allreduce`, `MPI_Allgatherv`, `MPI_Bcast`, `MPI_Barrier`,
`MPI_Iallreduce`, `MPI_Test` and `MPI_Wait`, times each one and forwards it to its
`PMPI_` twin. This is the MPI standard's profiling interface, the
mechanism tools like mpiP use. It counts independently of the engine's own
counters.

Per rank, over 4 repetitions (1 warmup + 3 timed), it counted:

- **calls and bytes, exactly as the design predicts:**
  - 15,360 allreduces of exactly 2,304 B (4 x 64 decode steps x 60);
  - 240 allreduces of 294,912 B (4 prefills x 60);
  - 260 logits allgathers.

  The engine's own counters saw 3,900 allreduces per repetition, the same
  count.
- **time per call in the model, mostly waiting:**
  - the two PMPI runs at 4 ranks happened to run slow (125-156 tok/s,
    against 242 for the best repetition). In them a 2.3 KB allreduce took
    30-37 us on average, and even the least-waiting rank spent 28-34 us per
    call. In the 45 ordinary 4-rank repetitions, the engine's counters give
    a median of 9.5 us per call, and 3.8 us in the best, against 2.0 us in
    the isolated sweep;
  - at 2 ranks the spread across ranks shows the imbalance: one rank spent
    0.19-0.23 s per run inside decode-sized allreduces and the other
    0.02 s. That is consistent with the rank with 3 heads waiting inside
    each call for the rank with 6.

### Overlapping the allreduce with compute

`Model::set_overlap_chunks(K)` (`--overlap K` in the bench) cuts o_proj
and down_proj into K chunks:

- in decode, by output features, in granules of 8 floats;
- in prefill, by token rows.

Each chunk's `MPI_Iallreduce` starts as soon as the chunk is computed.
`MPI_Test` drives progress between chunks, and every request is waited
for before the residual add. Decode is bit-identical to the blocking path.
Prefill is within the matmul tolerance, because the kernels tile by row
count. The tests cover 1-4 ranks, and SmolLM2 at K 7 against the oracle.

The overlap section of the study ran twice, 25-55 repetitions per
configuration, with the K order alternating between rounds. Results are
pooled:

| Ranks | K | Allreduces per decode token | Decode tok/s, best (median) | vs K 1 | Inside allreduce calls, ms/token | Done before wait | Prefill tok/s, best (median) | vs K 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 60 | 228 (201) | 1.00x | 0.46 | - | 826 (625) | 1.00x |
| 2 | 2 | 120 | 223 (197) | 0.98x | 0.54 | 0% | 791 (620) | 0.96x |
| 2 | 4 | 240 | 214 (191) | 0.94x | 0.64 | 22% | 768 (622) | 0.93x |
| 2 | 8 | 480 | 208 (182) | 0.91x | 0.85 | 48% | 750 (584) | 0.91x |
| 4 | 1 | 60 | 215 (134) | 1.00x | 2.25 | - | 1121 (693) | 1.00x |
| 4 | 2 | 120 | 233 (141) | 1.08x | 2.23 | 0% | 1243 (720) | 1.11x |
| 4 | 4 | 240 | 234 (135) | 1.09x | 2.44 | 14% | 1223 (668) | 1.09x |
| 4 | 8 | 480 | 213 (128) | 0.99x | 2.92 | 28% | 1101 (683) | 0.98x |
| 8 | 1 | 60 | 196 (111) | 1.00x | 3.81 | - | 1149 (786) | 1.00x |
| 8 | 2 | 120 | 161 (104) | 0.83x | 4.58 | 0% | 984 (794) | 0.86x |
| 8 | 4 | 240 | 165 (112) | 0.84x | 4.40 | 5% | 1066 (703) | 0.93x |
| 8 | 8 | 480 | 136 (91) | 0.70x | 6.09 | 20% | 1077 (725) | 0.94x |

**Overlap did not help on this machine.**

- **2 ranks:** these runs are the steadiest, and each step up in K is
  slower. The time inside allreduce calls grows from 0.46 to 0.85 ms per
  token.
- **4 ranks:** the differences are inside the noise. The medians differ
  by at most 10%. The baseline's best here is 215 tok/s, against 242 in the
  strong-scaling runs, so the +8-9% bests are not a gain.
- **8 ranks:** every K is slower.

Three reasons, each visible in the table:

- **There is little to hide.** At 2-4 ranks the transfer is 0.05-0.11 ms
  of a 4.3-4.5 ms token. The rest of the time in collectives is waiting
  for a slower rank, and overlap cannot hide that: no rank can finish a
  reduction before its peers have computed their part of it.
- **Nothing advances between MPI calls.** Open MPI moves a non-blocking
  collective forward only inside an MPI call on the same rank, here
  `MPI_Test` at chunk boundaries and the final `MPI_Wait`. Under
  `MPI_THREAD_FUNNELED` there is no progress thread. At K 2, not one
  request had completed by its wait. At K 8, 48% had at 2 ranks and 20%
  at 8.
- **Every extra message pays the fixed per-message cost.** At K 8 a
  decode token makes 480 allreduces of 288 B instead of 60 of 2.3 KB. In
  the allreduce sweep a 288 B message costs about a third as much as a
  2.3 KB one, so the eight together cost about 3 times as much. Prefill also reads each weight once per chunk, and its
  smaller row blocks run slower kernels.

Overlap would pay where those three conditions reverse:

- the transfer, not waiting, is the cost: wider models and slower
  networks;
- the network makes progress on its own: RDMA offload, or an MPI progress
  thread;
- messages stay large enough after chunking, as in prefill on a cluster.

## What a cluster would change

**This section is a model, not a measurement.** It applies an alpha-beta
network model to the per-token work measured above, to estimate what
tensor-parallel decode would do across nodes.

![Cluster model](figures/cluster_model.svg)

Assumptions:

- **One node is this laptop.** A SmolLM2-135M decode step takes 4.25 ms on
  it: the best single-process run, at 4 threads. Each node adds its own
  memory bandwidth, so the compute part shrinks across nodes. It is not
  divided by exactly p: it is multiplied by the largest rank's share of the
  weights under the planner's actual split (0.533 at 2 nodes, 0.150 at 8,
  for SmolLM2). SmolLM2 stops at 9 nodes, its query-head count.
- **Communication** is 60 allreduces of hidden x 4 bytes and one logits
  allgather per token. Each allreduce costs the cheaper of two textbook
  algorithms. Recursive doubling costs s x (alpha + n/B), with s = log2 p
  steps for a power of two and floor(log2 p) + 2 otherwise (Thakur,
  Rabenseifner and Gropp 2005). A ring costs 2(p-1) alpha + 2(p-1)/p x n/B
  (Patarasuk and Yuan 2009). Recursive doubling is the cheaper at every p
  modelled.
- **Two networks:**
  - fast: alpha = 2 us per step, B = 25 GB/s, roughly a 200 Gb/s
    InfiniBand- or Slingshot-class fabric;
  - slow: alpha = 10 us, B = 10 GB/s.

  These are assumed values, not measurements of any machine.
- **A second model:** the same calculation for Llama-3-8B's shapes (32
  layers, hidden 4096, 32 query heads in 8 KV groups, MLP 14336, untied
  vocabulary of 128256). Its one-node time is the laptop's, scaled by the
  weights a decode step reads: 55.8x, or 237 ms per token.

| Model | Network | 2 nodes | 4 | 8 | 16 | 32 | Communication share at 8 nodes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | fast | 1.8x | 3.1x | 4.1x | - | - | 38% |
| SmolLM2-135M | slow | 1.5x | 1.8x | 1.7x | - | - | 75% |
| Llama-3-8B shapes | fast | 2.0x | 4.0x | 7.9x | 14.8x | 26.1x | 2% |
| Llama-3-8B shapes | slow | 2.0x | 3.9x | 7.4x | 12.9x | 19.7x | 7% |

The conclusion is the standard one, and the numbers say why:

- **Tensor parallelism across nodes pays only for a wide model.**
  SmolLM2's per-layer work is about 110 us at 1 node, not counting the LM
  head, and shrinks with every node added. Its 2 allreduces per layer cost
  2-10 us each on the fast network (10-50 us on the slow one), growing
  with log2 p rather than shrinking. So the speedup flattens by 8 nodes on
  the fast network, where communication reaches 38% of the step (54% at
  9), and communication passes half the step by 3 nodes on the slow one.
- **For an 8B-class model the same allreduces stay under 10% of the step**
  up to 32 nodes on a fast fabric.
- **On a real cluster**, a small model would run as replicas, one per node
  or per socket, splitting requests rather than layers (data parallelism).
  Tensor parallelism would stay inside a node, where the latency is lowest.
  That is how Megatron-LM is deployed: tensor parallelism within a node,
  pipeline and data parallelism across nodes.

Rank counts that are not powers of two pay two extra steps per
allreduce, so for SmolLM2 an extra node can make the step slower. On the
fast network 5 nodes give 2.8x against 3.1x at 4, and 9 give 3.5x against
4.1x at 8. On the slow one every such count is slower than the power of two
below it: 3 nodes give 1.3x, 2 give 1.5x.

What the model leaves out:

- network contention and the topology, which would make real numbers worse;
- costs a two-parameter alpha + n/B misses, such as protocol switches
  between message sizes. On this laptop the fit underestimates the 2.3 KB
  decode message by 1.7-1.8x. A real network has its own such steps, which
  would make the real numbers worse;
- interference and OS noise, which the noise section above shows matter,
  and which would also make them worse;
- overlap of communication with compute, which could make them better on
  a network with its own progress (it did not help here; see above);
- the fact that real nodes are not this laptop.

## Pipeline parallelism and TP x PP

[pipeline.md](pipeline.md) describes the design: whole layers per stage,
hidden states passed on with `MPI_Send`/`MPI_Recv`, and the last stage's
logits broadcast to every rank. This section is the performance study,
run with the same protocol as the tensor-parallel one: SmolLM2-135M, bf16,
1 kernel thread per rank, a 128-token prefill and then 64 decode tokens.
Each run is one `mpirun` of `minillm_mpi_bench --grid --pp S`, with the
grids interleaved round by round (alternate rounds in reverse order). Each
figure is the best of 10 runs x 5 repetitions per grid, from two passes. The
raw data is
[`bench/results/mpi-pp1.jsonl`](../bench/results/mpi-pp1.jsonl),
[`-pp2`](../bench/results/mpi-pp2.jsonl) and
[`-pp3`](../bench/results/mpi-pp3.jsonl), the baselines for the
micro-batch sweep. The 1-minute load average during the runs had a median
of 6.1 and a maximum of 8.1, from other jobs on the machine. A grid is
written TP x PP: `2 x 4` is 4 stages of 2 tensor-parallel ranks.

**In short: on this machine pipeline parallelism does not speed up a
single sequence. In decode, the stages run strictly one after another.
In a prefill, micro-batches recover part of the loss, but tensor
parallelism alone is faster at every rank count. What PP does buy is
memory per rank.**

| grid | ranks | decode tok/s, best (median) | vs 1 x 1 | prefill tok/s, best (median) | vs 1 x 1 | weights per rank, MB (largest) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 x 1 | 1 | 185 (173) | 1.00x | 530 (506) | 1.00x | 269 |
| 2 x 1 | 2 | 234 (227) | 1.26x | 941 (825) | 1.78x | 172 |
| 1 x 2 | 2 | 181 (159) | 0.98x | 523 (442) | 0.99x | 191 |
| 4 x 1 | 4 | 243 (240) | 1.31x | 1638 (1326) | 3.09x | 114 |
| 2 x 2 | 4 | 231 (220) | 1.25x | 832 (677) | 1.57x | 130 |
| 1 x 4 | 4 | 154 (138) | 0.83x | 444 (380) | 0.84x | 127 |
| 4 x 2 | 8 | 145 (133) | 0.78x | 770 (689) | 1.45x | 93 |
| 2 x 4 | 8 | 92 (81) | 0.50x | 508 (431) | 0.96x | 95 |
| 1 x 8 | 8 | 58 (54) | 0.31x | 300 (274) | 0.57x | 92 |

Every grid fits: SmolLM2's 30 layers allow up to 30 stages, and 4 TP ranks
per stage is a valid head split (1 + 2 + 3 + 3 query heads). The
8-rank grids run 8 processes on 4 performance and 6 efficiency cores, so
at least 4 ranks run on efficiency cores.

![Grids](figures/pp_grids.svg)

### Why decode does not get faster

With one sequence, token t + 1 cannot start until token t has gone
through every stage. In each decode step one stage computes and the
others wait, so a token costs the **sum** of the stages' compute, not the
largest stage's. The bench splits each rank's time per token into compute
and time inside `send`, `recv` and the logits broadcast. For a stage
before the last, both `recv` and the broadcast mostly mean waiting for
the other stages.

| grid | stage | compute, ms/token | recv (waits for earlier stages) | logits bcast (waits for later stages) |
| --- | --- | --- | --- | --- |
| 1 x 2 | 0 (layers 0-18) | 2.88 | 0.00 | 2.63 |
| 1 x 2 | 1 (layers 19-29 + LM head) | 2.63 | 2.88 | 0.01 |
| 1 x 4 | 0 | 1.78 | 0.00 | 4.71 |
| 1 x 4 | 1 | 1.78 | 1.77 | 2.94 |
| 1 x 4 | 2 | 1.56 | 3.54 | 1.38 |
| 1 x 4 | 3 | 1.36 | 5.10 | 0.03 |

(best decode runs. 1 x 4's stages hold layers 0-9, 10-19, 20-28, and 29
plus the LM head. Their compute sums to 6.48 ms/token, and so does the
run.)

- **1 x 2**: 2.88 + 2.63 = 5.5 ms of compute per token, against 5.4 ms
  (185 tok/s) for one process. Each stage reads half the weights, and each
  has the memory bandwidth to itself while the other waits. Nothing
  overlaps, so the best case is to match one process. Reaching 0.98x of
  it says the transport is nearly free: a 2.3 KB hidden-state `send` takes
  0.001-0.003 ms, and the last stage spends 0.011-0.015 ms broadcasting
  the logits.
- **1 x 4**: the compute adds up to 6.5 ms, not 5.4. The work is the same,
  but run as four short bursts on four different cores. Each burst starts
  with cold caches and a core that has been idle-waiting, and at 4 ranks
  one of the cores need not be a performance core.
- **1 x 8**: 17.2 ms per token. Stages 0-4 hold 5 layers each and take
  2.1-2.5 ms for them, about 0.46 ms per layer, against 0.18 on the 1 x 4
  grid. The last stage, 1 layer plus the LM head, takes 3.9 ms against
  1.4 on 1 x 4. Every stage is about 2.5x slower per layer. The run puts
  8 processes on 4 performance and 6 efficiency cores, with 7 of them
  spinning in `MPI_Recv` or `MPI_Bcast` at any moment. The data does not
  separate efficiency cores from contention, but either way the chain is
  only as fast as the sum of its links. The plan also prices layers and
  the LM head by the weights they read, which assumes equal cores.

The waiting `MPI_Recv` busy-polls (Open MPI's shared-memory transport
spins), so a waiting rank still occupies a core. On a cluster each stage
would have its own node and memory, and the conclusion would stand: one
sequence's decode through S stages is S sequential pieces. PP decode pays
only with several sequences in flight, one per stage, which minillm does
not batch.

TP x PP lands between the two. 2 x 2 (1.25x) is close to 2 x 1 (1.26x):
each stage is a 2-rank TP group with its share of the speedup, and the
stages add their times. Adding stages to TP never helped decode here.

![Decode breakdown, 1 x 4](figures/pp_decode_breakdown.svg)

### Prefill: the bubble and micro-batches

Without micro-batches a prefill is one batch, and it too passes through
the stages one after another. The measured idle share, `1 - mean(compute)
/ wall`, is exactly the GPipe bubble `(S - 1) / (M + S - 1)` at M = 1:
0.50 at 2 stages, 0.75 at 4, 0.88 at 8. `set_pipeline_microbatches(M)`
cuts the prompt into M row blocks so that stages overlap:

| grid | prompt | M = 1 | M = 2 | M = 4 | M = 8 | M = 16 | idle share at best M (bubble formula) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 x 2 | 128 | 478 | 561 | **599** | 575 | 577 | 0.32 (0.20) |
| 1 x 4 | 128 | 394 | 495 | 638 | 692 | **758** | 0.34 (0.16) |
| 1 x 8 | 128 | 235 | 392 | 576 | 742 | **781** | 0.51 (0.30) |
| 2 x 2 | 128 | 619 | 743 | **803** | 767 | 760 | 0.38 (0.20) |
| 1 x 4 | 512 | 373 | 460 | 607 | 712 | **765** | 0.34 (0.16) |
| 1 x 8 | 512 | 219 | 353 | 534 | 718 | **834** | 0.45 (0.30) |

(prefill tok/s, best of 3 interleaved rounds x 5 repetitions; the
baselines from the same kind of runs: 1 x 1 531 and 489, 2 x 1 941 and
857, 4 x 1 1658 and 1501 tok/s at 128 and 512 tokens.)

- **Micro-batches help PP prefill a lot**: 1 x 8 goes from 235 to 781
  tok/s (3.3x) at 128 tokens, and 1 x 4 from 394 to 758 (1.9x). The best
  PP prefill beats one process: 1 x 4 at M = 16 is 1.43x of 1 x 1 at 128
  tokens, and 1 x 8 at M = 16 is 1.71x at 512 tokens.
- **The measured idle share stays above the formula**, and more so as M
  grows. The formula assumes a micro-batch costs 1/M of the batch, but
  smaller row blocks run the matmul kernels less efficiently. A 128-token
  prompt in 16 micro-batches gives 8-row matmuls, and the kernels pick
  their tiles by row count (see the overlap section). So 1 x 2 is best at
  M = 4 and slower at 8.
- **Tensor parallelism is still better per rank.** 4 x 1 prefills at
  1658 tok/s, and the best 4-rank PP (1 x 4, M = 16) at 758. TP splits
  every matmul and leaves no bubble. Its cost is 60 allreduces per pass,
  which shared memory makes cheap (see above).

![Micro-batches](figures/pp_microbatches.svg)

### What PP buys: memory per rank

| grid | weights per rank, MB (largest rank) | KV cache, MB (rank 0, 192 positions) |
| --- | --- | --- |
| 1 x 1 | 269 | 8.85 |
| 2 x 1 | 172 | 2.95 |
| 1 x 2 | 191 | 5.60 |
| 4 x 1 | 114 | 2.95 |
| 1 x 4 | 127 | 2.95 |
| 1 x 8 | 92 | 1.47 |

PP cuts the layers, and with them their weights and KV cache, by the
stage count. With no limit from head counts, it scales to as many stages
as there are layers. TP cuts finer per rank at small counts here, because
it also splits the LM head. PP keeps the tied 56.6 MB embedding whole on
two ranks (stage 0 embeds, and the last stage uses it as the LM head).
For SmolLM2 neither split matters, since the model fits one process. For
a model that does not fit one node, PP is how its layers get spread
across nodes, and TP within a node is how each stage gets fast.

### The logits broadcast

Every rank gets the logits because the last stage broadcasts them, 192
KB per token (pipeline.md). The bench's `--logits-rank0` switch replaces
that broadcast with the last stage's argmax and a 4-byte broadcast of the
token. It is a measurement switch, and `forward()` keeps its contract.

| grid | with broadcast, tok/s | token only, tok/s | ratio | last stage's broadcast, ms/token |
| --- | --- | --- | --- | --- |
| 1 x 2 | 160.2 | 160.4 | 1.001x | 0.013 |
| 2 x 2 | 220.6 | 223.4 | 1.013x | 0.015 |
| 1 x 4 | 138.8 | 139.3 | 1.003x | 0.025 |
| 1 x 8 | 57.3 | 58.0 | 1.013x | 0.068 |

(pass 1; pass 2 gave 0.970x-1.030x with no consistent sign, which is the
run-to-run noise. The rightmost column is a direct timing of the transfer
on the rank that sends it.)

The broadcast costs 0.013-0.068 ms per token, 0.2-0.4% of a decode step
on every grid. That is below what end-to-end timings on this machine can
resolve. **Recommendation: keep the broadcast.** It keeps `forward()`'s
contract and the CLI simple, and removing it would save at most 0.4%. It
would start to matter only where the transfer is expensive relative to
the step: a large vocabulary over a slow network.

## Limitations

- **One machine.** Every rank shares one memory system, so the ranks
  compete for the bandwidth that decode is bound by. Adding ranks past the
  point where they saturate it cannot help, however cheap the
  communication is. On a cluster each node brings its own memory bandwidth.
  That is the main way the laptop understates what tensor parallelism can
  do, and why its results should not be extrapolated to a cluster.
- **Shared-memory transport only.** Open MPI's `sm` BTL moves data
  between processes on one host. Open MPI has no single-copy mechanism on
  macOS (its XPMEM, CMA and KNEM components are Linux-only), so every
  message is copied into a shared buffer and out again. No InfiniBand, Slingshot or TCP path was exercised. The latency
  and bandwidth numbers above describe the memory system plus Open MPI's
  shared-memory protocols, not any network.
- **Heterogeneous cores, no pinning.** The M4 has 4 performance and 6
  efficiency cores, and macOS lets neither the program nor `mpirun` pin a
  process to a core. Up to 4 ranks can all run on performance cores; at 8,
  at least 4 cannot, and every rank waits for the slow ones at each
  allreduce.
- **A shared machine.** Other jobs were running during the study (median
  load average 7.7), and the study ran at `nice -n 15`, below them.
  Interleaving spreads that noise over every configuration of a section, and the best repetition estimates each
  configuration's undisturbed speed. Still, treat differences of a few
  percent as noise. Decode with 4 ranks against 4 threads (242 vs 235
  tok/s) is such a difference.
- **Small model.** SmolLM2-135M's layers are narrow. A decode step spends
  about 150 us per layer in one process at 1 thread, not counting the LM
  head (190 us with it), and about 38 us per rank at 4 ranks if that work
  divided evenly. That is the regime where a 0.6-5 us
  allreduce, twice per layer, matters most. Wider models move the balance
  towards compute.
- **The 2-rank head split is 3 + 6.** It is the only valid split under the
  grouped-query constraint, so at 2 ranks attention is imbalanced and the
  rank with 3 heads waits. A 4 + 5 split gives each rank unequal parts of
  two groups, such as 3 query heads on one KV head and 1 on another. The
  attention kernel maps query head h to KV head h / group with a single
  group size, so such a rank would need one attention call per group (or a
  per-head KV map). That is possible, but not implemented.
- **Pipeline parallelism runs one sequence at a time.** It is built
  ([pipeline.md](pipeline.md)) and measured
  [above](#pipeline-parallelism-and-tp-x-pp), but `Model` holds a single
  sequence, so in decode the stages run one after another and latency does
  not improve. Decode would gain only with several sequences in flight, one
  per stage; micro-batches overlap the stages in a prefill only. Its other
  uses, fitting a model larger than one node's memory and sending fewer
  messages across a slow network (one activation per stage boundary and a
  logits broadcast, instead of two allreduces per layer), do not arise for
  a 135M model on one machine. Tensor parallelism is the form of model
  parallelism that can lower a single request's latency.
- **CPU only, fp32 arithmetic.** The communication is fp32 partial sums
  (2.3 KB per allreduce in decode). Reducing in bf16 would halve the bytes
  and cut each allreduce by roughly 12-24%, but the allreduces are 2.5% of
  a decode token, so it would barely matter here.

## Reproducing

```sh
brew install open-mpi                       # or: apt install libopenmpi-dev openmpi-bin
cmake --preset mpi && cmake --build --preset mpi
ctest --preset mpi -L mpi                   # mpi_np1, mpi_np2, mpi_np4, mpi_cli

mpirun -np 4 build/mpi/src/minillm-mpi --model models/SmolLM2-135M \
  --prompt "The capital of France is" --max-tokens 24

bench/mpi/run_study.sh bench/results/mine.jsonl   # about 11 minutes
python3 bench/mpi/plot.py bench/results/mine.jsonl --out docs/figures
```

`run_study.sh` runs each measurement as one `mpirun` of
`minillm_mpi_bench`, under `nice -n 15`. It refuses to start a run
outside 08:00-21:30, because other jobs own this machine overnight. The raw results behind every figure here are the three runs of
the study,
[`bench/results/mpi-study1.jsonl`](../bench/results/mpi-study1.jsonl),
[`-study2`](../bench/results/mpi-study2.jsonl) and
[`-study3`](../bench/results/mpi-study3.jsonl), and the overlap
section's two runs,
[`mpi-overlap1`](../bench/results/mpi-overlap1.jsonl) and
[`-overlap2`](../bench/results/mpi-overlap2.jsonl). Each holds one JSON object
per measurement, with the load average at the time. The figures come from
`python3 bench/mpi/plot.py bench/results/mpi-study{1,2,3}.jsonl`, and the
overlap table from `bench/results/mpi-overlap{1,2}.jsonl`. The pipeline
study is `ROUNDS=5 SECTIONS="pp_grid pp_logits"` twice (`mpi-pp1`,
`mpi-pp2`; `mpi-pp1` also holds `ROUNDS=3 SECTIONS=pp_micro`), then
`ROUNDS=5 SECTIONS=pp_micro_base` (`mpi-pp3`), plotted with
`python3 bench/mpi/plot.py bench/results/mpi-pp{1,2,3}.jsonl`.
