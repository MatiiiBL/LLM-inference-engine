# Pipeline parallelism, and tensor x pipeline (design note)

Status: implemented. This note was written and committed before the code
and is kept as the design; the last section records what the smoke run
showed. It extends the tensor parallelism of [distributed.md](distributed.md);
read that first.

## What changes

Tensor parallelism (TP) gives every rank a slice of every layer. Pipeline
parallelism (PP) gives every *stage* whole layers: stage `s` of `S` runs
layers `[b_s, e_s)` and nothing else. The two combine: a world of
`T x S` ranks is a grid of `S` stages, each stage a TP group of `T` ranks
that splits its own layers exactly as the whole model is split today.

```
world rank w = stage * T + tp_rank

            tp_rank 0   tp_rank 1          (TP group = one row: allreduces)
  stage 0     w0          w1      ── layers [0, b1), embedding
  stage 1     w2          w3      ── layers [b1, 30), final norm, LM head
              │           │
              PP group = one column: send/recv of hidden states, logits bcast
```

Two communicators per rank, made with `MPI_Comm_split` of `MPI_COMM_WORLD`:
the TP communicator (colour = stage, key = tp_rank) and the PP communicator
(colour = tp_rank, key = stage). The model code still knows nothing about
MPI: `Communicator` gains `send` and `recv` of floats, the thread-backed test
communicator implements them with mailboxes, `MpiCommunicator` with
`MPI_Send`/`MPI_Recv`.

## Layer partitioning

`plan_pipeline(cfg, S)` returns contiguous layer ranges. The cost it
balances is the weights a decode step reads, since decode is memory-bound
(distributed.md): one unit per layer's projection weights, plus, on the last
stage, the LM head (`vocab x hidden`; for SmolLM2 that is 28.3M weights,
8.0 layers' worth). The embedding lookup on stage 0 reads one row and costs
nothing. A small dynamic program minimises the largest stage's cost, every
stage getting at least one layer. For SmolLM2 at `S = 2` that is 19 + 11
layers (19 vs 19 units), not 15 + 15.

## Who owns what

| | stage 0 | middle stages | last stage |
| --- | --- | --- | --- |
| embedding | yes | no | only if tied (it is the LM head) |
| layers | its range | its range | its range |
| final norm, LM head | no | no | yes (vocab-sharded across its TP group) |
| KV cache | its layers only | its layers only | its layers only |

The KV cache is allocated per stage for that stage's layers
(`kv_cache().n_layers() == layers().size()`), and indexed by local layer;
inside a stage it is further sharded by KV head as under TP. Activations
(the scratch arena) are per rank as before; only `[n, hidden]` crosses a
stage boundary.

## Forward pass

Every rank of the grid calls `forward(tokens, start_pos)` with the same
arguments (the collective contract of TP, extended to the grid). Stage `s`:

1. stage 0 embeds the tokens; any other stage receives `h` `[n, hidden]`
   from stage `s - 1` (same tp_rank, over the PP communicator);
2. runs its layers (with TP collectives inside the stage, if `T > 1`);
3. a non-last stage sends `h` to stage `s + 1`;
4. the last stage applies the final norm and the LM head (allgather over
   its TP group);
5. the last stage broadcasts the logits over the PP communicator, so every
   rank returns the same `[vocab]` logits, as under TP.

Every TP rank of a stage holds the replicated residual stream, so each
sends its own copy to its counterpart: `T` parallel point-to-point messages
per boundary, no gather/scatter. The broadcast of the logits (192 KB) costs
one collective per token; it keeps `forward()`'s contract (every rank gets
the logits) and lets the CLI pick tokens exactly as it does today.

### Decode

One sequence, one token per step: stages run one after another, so PP
cannot make a single-sequence decode faster. Its latency is the sum of the
stages plus `S - 1` hops plus the logits broadcast. What PP buys here is
memory: each rank holds `1/S` of the layers and of the KV cache. That is
the honest expectation for the smoke benchmark: tok/s at `S = 2` at or a
little below `S = 1`.

### Prefill: micro-batches

A prompt of `n` tokens can be cut into `M` micro-batches of rows. Causal
attention makes this legal: micro-batch `j` only attends to positions up to
its own, which are already in the stage's KV cache. Stage `s` then works on
micro-batch `j` while stage `s + 1` works on `j - 1` (GPipe-style fill and
drain, forward only, no bubble for backward). `Model::set_pipeline_microbatches(M)`,
default 1, opt-in like `set_overlap_chunks`. Cuts depend only on `n` and
`M`, so every rank cuts alike. The hidden-state hook then sees each
micro-batch's rows separately.

## What is bitwise, what is within tolerance

| Comparison | Expected |
| --- | --- |
| PP (`T = 1`, `M = 1`) vs single process | **bitwise**: logits, all 31 hidden states, every stage's KV cache vs the same layers of the single-process cache, greedy ids. Each stage runs the same ops on the same bytes; send/recv and broadcast copy bits. |
| TP x PP (`M = 1`) vs TP alone at the same `T` | **bitwise**: the stage's TP group runs the same shards with the same allreduces. |
| TP x PP vs single process | within tol (as TP today); same greedy ids as the oracle. |
| PP with `M > 1` vs single process fed the same micro-batches one `forward()` at a time | **bitwise** (same calls, same shapes). |
| PP with `M > 1` vs a whole-prompt single-process prefill | within `tol::kLogits` / `kHiddenState` (the kernels tile by row count); same greedy ids. |
| Replicas inside a TP group, and across stages for the logits | bitwise, checked by fingerprint. |

The tests assert exactly these, in the existing style: ranks as threads in
`test_parallel` (every build, sanitizers included, with the SmolLM2
workload cut under sanitizers), and mpiexec cases in `test_mpi` at np 2
(`S = 2`) and np 4 (`S = 2, T = 2`, and `S = 4`).

## Not in scope

Multiple sequences in flight (which is what makes PP decode pay), activation
recompute, uneven TP degrees per stage, and the performance study. The
smoke benchmark is the `minillm-mpi --pp S` tok/s line.

## Implementation and smoke results

The code follows the design above: `plan_pipeline`, `grid_position` and
`stage_weights` in [`parallel.h`](../include/minillm/parallel.h);
`ParallelGroups`, the stage-aware constructor and `from_dir`, `layers()` and
`set_pipeline_microbatches` in [`model.h`](../include/minillm/model.h);
`MpiCommunicator(color, key)` (`MPI_Comm_split`) and `send`/`recv`
(`MPI_Send`/`MPI_Recv`) in
[`mpi_communicator.h`](../include/minillm/mpi_communicator.h); and
`minillm-mpi --pp S [--microbatches M]`.

Tests: `tests/parallel/test_pipeline.cpp` (ranks as threads, `ThreadGrid`)
and `tests/mpi/test_mpi_pipeline.cpp` (part of `test_mpi`, so ctest's
`mpi_np1`, `mpi_np2`, `mpi_np4` and `ci/run.sh mpi` run it). Every bitwise
row of the table above is asserted as bitwise; the tolerance rows at
`tol::kMatmul` for the tiny model, and against the oracle at the
single-process tolerances for SmolLM2 (1 x 2 and 2 x 2 grids).

Smoke run, not a measurement: one M4, bf16 (auto), 1 kernel thread per
rank, one run each of `minillm-mpi --prompt "The capital of France is"
--max-tokens 64` on a shared machine. Every grid printed the same 64
greedy ids.

| ranks | grid (TP x stages) | decode tok/s |
| --- | --- | --- |
| 1 | 1 x 1 | 174 |
| 2 | 2 x 1 | 227 |
| 2 | 1 x 2 | 165 |
| 4 | 4 x 1 | 217 |
| 4 | 2 x 2 | 212 |
| 4 | 1 x 4 | 136 |

As expected for one sequence, pure PP decode is slower than one process
(the stages run one after another, plus hops and the logits broadcast), and
TP x PP sits near TP alone. The performance study is a separate task.
