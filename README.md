# minillm

[![ci](https://github.com/MatiiiBL/LLM-inference-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MatiiiBL/LLM-inference-engine/actions/workflows/ci.yml)

**A from-scratch Llama-architecture LLM inference engine in C++20 whose
greedy generations match PyTorch token for token on its test prompts, with
every optimized kernel checked against a scalar reference and the reference
against torch.**

<!-- TODO(Matías): add demo GIF at media/demo.gif (docs/ is gitignored) -->

GPU backend: [minillm-metal](https://github.com/MatiiiBL/minillm-metal)
(Metal kernels for the same forward pass, benchmarked against this engine).

A small LLM inference engine in C++20. Target model:
[HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
(Llama architecture, safetensors weights). Compute is fp32 throughout.

Correctness over speed. Every kernel exists twice: a naive scalar reference
that is checked against PyTorch, and an optimized version that is checked
against the reference. Nothing gets faster before it is right.

```
include/minillm/   the interfaces — eleven headers, no implementation
src/ops_ref/       naive scalar reference ops (the in-repo oracle)
src/ops/           the optimized kernels
src/mpi/           optional: MPI communicator and the minillm-mpi CLI
oracle/            generate.py: the PyTorch golden data
bench/             minillm_bench: ops:: vs ref::, prefill/decode tok/s, peak RSS
                   (bench/mpi/: the tensor-parallel scaling study)
ci/                run.sh: the whole CI pipeline as one local command
```

## Results

Target: SmolLM2-135M (30 layers, hidden 576, vocab 49152).

- **Exact greedy decoding.** 64-token greedy generations match the PyTorch
  fp32 oracle id for id on all 3 oracle prompts (5, 6 and 15 tokens), with
  f32 and with bf16 weights; all 31 hidden states and the final logits are
  checked against torch layer by layer (`tests/model/`).
- **Logits within 4.6e-5 of torch** (max abs error, worst oracle prompt, f32
  weights; 4.7e-5 with bf16), measured in the `release` preset on arm64
  (AppleClang 21), where `tests/model/` prints the error per prompt. The
  tests hold the logits to 3e-4 + 1e-4 × |logit|.
- **Weights in 538 → 269 → 143 MB of memory** for `f32` → `bf16` → `q8_0`.
  `bf16` is lossless for this checkpoint; `q8_0` costs a mean KL divergence
  from the fp32 engine of 7.71e-3 / 2.89e-3 / 1.86e-3 nats per position on
  the oracle prompts plus their 64-token greedy continuations / a prose
  corpus / a code corpus (218 / 1060 / 2748 positions, top-1 agreement
  97.7 / 97.2 / 98.6%). CI fails a run above 1.3-1.4x those values: a
  regression gate set from these measurements, not an independent quality
  bar.

Throughput (prefill/decode tok/s, per-op speedups over the reference, peak
RSS) is measured by `minillm_bench`; see [Benchmarks](#benchmarks). No
results from it are quoted here (the `BENCH` line there only shows the
format); CI writes each run's to its job summary. The tok/s under
[Distributed (MPI)](#distributed-mpi) come from a separate study, at one
thread per rank.

## Tech stack

- C++20, CMake presets + Ninja; warning-free under `-Wall -Wextra -Wpedantic`
- Kernels: hand-written fp32 / bf16 / Q8_0 matmuls, RMSNorm, RoPE, attention
  with a KV cache, sampling, and a custom thread pool
- Testing: doctest, ASan + UBSan and TSan builds, PyTorch/transformers golden
  data (`oracle/generate.py`)
- Loading: in-repo safetensors loader and tokenizer; nlohmann/json for
  `config.json`, the safetensors header and `tokenizer.json`
- CI: GitHub Actions on Linux (GCC) and macOS (AppleClang)

## Requirements

- CMake >= 3.24, Ninja, a C++20 compiler (CI builds with GCC 13 and
  AppleClang 17; developed on AppleClang 21)
- Python 3.10+ for the oracle generator
- `ccache` is used automatically if it is on `PATH`

doctest and nlohmann/json are fetched by CMake. The only other dependency
is optional: an MPI library (Open MPI or MPICH) for the distributed build,
off by default; see [Distributed (MPI)](#distributed-mpi).

## Build and test

```sh
cmake --preset asan            # configure
cmake --build --preset asan    # build
ctest --preset asan            # test
```

Five presets, each with a matching build and test preset:

| Preset | What it is | When |
| --- | --- | --- |
| `debug` | `-O0 -g`, no sanitizer | in a debugger |
| `asan` | `-O2 -g`, ASan + UBSan, UB aborts | **the default** — develop here |
| `tsan` | `-O2 -g`, ThreadSanitizer | anything threaded |
| `release` | `-O3 -DNDEBUG` | the only preset to quote timings from |
| `mpi` | `release` + `MINILLM_MPI=ON` | the distributed build; needs MPI |

Build trees go in `build/<preset>/`. The build must be **warning-free**:
`-Wall -Wextra -Wpedantic` everywhere, and a warning is treated as a bug.

Run one module's tests directly for a faster loop:

```sh
./build/asan/tests/test_matmul              # all cases
./build/asan/tests/test_matmul -tc="*BF16*" # a subset, by test case name
ctest --preset asan -R matmul               # via ctest
```

## Running

`minillm` is the command-line front end. Once `oracle/generate.py` has
downloaded the checkpoint (see below):

```sh
./build/release/src/minillm --model models/SmolLM2-135M --prompt "The capital of France is"
```

It streams the continuation to stdout, and the load banner, timings and
anything else to stderr. `--help` lists every flag.

`--weights` chooses how the projections and the embedding are held in memory.
The norms stay f32, and the arithmetic is f32 whichever format you choose.

| `--weights` | Format | SmolLM2-135M | Weights computed with |
| --- | --- | --- | --- |
| `auto` (default) | bf16 where that is lossless, f32 otherwise | 269 MB (bf16) | the checkpoint's, unchanged |
| `f32` | f32 | 538 MB | the checkpoint's, unchanged |
| `bf16` | bf16, or an error where bf16 cannot hold a weight | 269 MB | the checkpoint's, unchanged |
| `q8_0` | 8-bit values with an f16 scale per 32 | 143 MB | rounded to 8 bits, held to their own oracle and a KL budget |

`auto` converts to bf16 only when every value it would convert is exact in
bf16, as it is for any checkpoint stored in bf16, SmolLM2-135M's included.
Otherwise it keeps f32, for example for a checkpoint stored in f32. Either
way no weight changes, so the results match `f32` up to the order of the
additions, and the greedy tokens are the fp32 oracle's. The load banner names
the format and why `auto` chose it. This one is from a single run on an M4;
the load time and the thread counts depend on the machine:

```
minillm: loaded models/SmolLM2-135M (llama, 30 layers, hidden 576, vocab 49152) in 0.15 s; bf16 weights (auto: exact in bf16), 269.1 MB; up to 10 threads, 4 for small calls
```

## Distributed (MPI)

With `-DMINILLM_MPI=ON` (the `mpi` preset), `minillm-mpi` splits the model
across MPI ranks with Megatron-style tensor parallelism. Each rank holds a
slice of every layer: its own attention heads, with their slice of the KV
cache, its own MLP features and its own vocabulary rows. The ranks combine
their partial sums with two `MPI_Allreduce` calls per layer and gather the
logits with one `MPI_Allgatherv`. A planner splits SmolLM2's 9 query heads
in 3 KV groups across any number of ranks up to 9, replicating a KV head
only where balance needs it.

```sh
brew install open-mpi            # or: apt install libopenmpi-dev openmpi-bin
cmake --preset mpi && cmake --build --preset mpi
ctest --preset mpi -L mpi        # test_mpi at 1, 2 and 4 ranks; minillm-mpi against minillm
mpirun -np 4 build/mpi/src/minillm-mpi --model models/SmolLM2-135M --prompt "The capital of France is"
```

The tensor-parallel model is held to the same PyTorch oracle as the
single-process one: identical greedy tokens at 1, 2 and 4 ranks in f32,
bf16 and q8_0 (and at 3 ranks in q8_0), and a q8_0 KL divergence within
2e-8 nats of the single-process one. The sharding is also
tested without MPI, with ranks as threads, in every build, including ASan
and TSan (on a shorter workload there).

Measured on one M4 laptop over shared memory, not a cluster (bf16
weights, 1 thread per rank; tok/s is the best of 45 repetitions; the
allreduce time is the median over 9 isolated sweeps, interpolated between
the measured 2 KB and 4 KB sizes):

| | 1 process | 2 ranks | 3 ranks | 4 ranks | 8 ranks |
| --- | ---: | ---: | ---: | ---: | ---: |
| decode tok/s | 175 | 231 | 245 | 242 | 201 |
| prefill tok/s (128 tokens) | 505 | 823 | 1149 | 1253 | 1159 |
| one 2.3 KB allreduce (a decode step makes 60) | | 0.6 us | | 2.0 us | 4.8 us |

What limits decode here is memory bandwidth, not MPI: all ranks read their
weights from the same memory and top out near 65 GB/s together, and
threads in one process stop at the same point.

`Model::set_overlap_chunks(K)` (`--overlap K` in `minillm_mpi_bench`)
splits each row-parallel matmul into K chunks and starts each chunk's
`MPI_Iallreduce` as soon as it is computed. On this machine that did not
help. The transfer it can hide is small, Open MPI makes no progress
between MPI calls, and K times as many messages each pay the fixed
per-message cost.

[docs/distributed.md](docs/distributed.md) has the design, the correctness
results, the scaling study with its figures, the overlap experiment, a
model of the cluster case and the limitations.

## Generating the oracle

The golden data is **not** committed — it is reproducible, and
`oracle/data/` and `models/` are gitignored. Tests that need it skip with a
message naming the missing file, so a fresh clone builds and tests green
before you run this.

```sh
python3 -m venv oracle/.venv
oracle/.venv/bin/pip install -r oracle/requirements.txt
oracle/.venv/bin/python oracle/generate.py
```

One command, idempotent, fixed seeds. It downloads the checkpoint (~270 MB)
into `models/SmolLM2-135M/`, loads it with transformers in float32 with
`attn_implementation="eager"`, and writes ~320 files into `oracle/data/`:

| Directory | What |
| --- | --- |
| `ops/` | inputs and torch outputs for every op in `ops.h`, at toy shapes and at the model's real shapes |
| `tokenizer/` | 26-case edge-case corpus with token ids, with and without special tokens |
| `weights/` | per-layer-type samples: shape, stored dtype, first 16 values, fp32 sum |
| `attention/` | layers 0 and 15 stage by stage: q/k/v projections, post-RoPE q/k, attention output, o_proj |
| `model/` | 3 prompts: input ids, all 31 hidden states, logits, 64-token greedy generation |
| `model_q8_0/` | the same, on Q8_0-rounded weights, plus the SHA-256 of every Q8_0 tensor's blocks |
| `manifest.json` | every file with its shape, dtype and description, plus the versions used |

Use `--skip-download` to regenerate from an already-downloaded checkpoint
without touching the network. `--model-id`, `--models-dir` and `--out-dir`
override the defaults.

After generating, re-run `ctest --preset asan`: the skip summary printed at the
end of each test binary should be empty.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and
pull request, on Linux (GCC) and macOS (AppleClang). Each of its steps is a
stage of [`ci/run.sh`](ci/run.sh), so the same pipeline runs locally from a
clean clone with one command:

```sh
ci/run.sh              # oracle -> asan -> tsan -> bench
ci/run.sh asan         # or any subset of stages, in the order given
```

A run fails on:

- **Any warning** while building `asan`, `tsan` or `release`. Compiler warnings
  become errors through `CMAKE_COMPILE_WARNING_AS_ERROR`, which stays set in
  that build tree afterwards, so an incremental build cannot hide one. The
  build log is also grepped for linker and CMake warnings.
- A failing test under ASan+UBSan or under TSan.
- **Any skipped oracle check.** With `oracle/data/` and `models/` in place there
  are none, so a skip means one of them is missing or broken. That should be a
  red run, not a suspiciously fast green one. Skips that are pending another
  workflow's module are listed but not counted; they are an explicit list,
  `PENDING_SKIPS` in `ci/run.sh`, and every other skip fails the run however
  it is worded. `MINILLM_ALLOW_ORACLE_SKIPS=1` turns the failure into a report.
- The Q8_0 KL gate going over its budget, or skipping. The bench stage runs
  it from the `release` build before the benchmark.
- The benchmark exiting non-zero.

A second job, `fresh clone, no oracle`, runs the three commands from
[Build and test](#build-and-test) verbatim, with no oracle and no caches. It
checks that the oracle checks skip there instead of failing.

A third job, `mpi (ubuntu-24.04)`, installs Open MPI and runs
`ci/run.sh mpi`, a stage that no default run includes. It builds the `mpi`
preset with zero warnings and runs the tensor-parallel tests in release:
`test_mpi` under `mpiexec` at 1, 2 and 4 ranks, and `test_parallel` with
its full oracle workload, which the sanitizer builds cut to one prompt. It
also runs the `minillm-mpi` binary at 4 ranks, which must print the ids and
the text `minillm` prints. It fails unless each rank count printed the
tensor-parallel q8_0 KL gate's three results.

CI caches `oracle/data/` + `models/` (key: `oracle/generate.py` +
`oracle/requirements.txt`), the FetchContent sources in `.cache/fetchcontent/`
(key: the pinned URLs and hashes in `CMakeLists.txt`), and ccache.

## Benchmarks

```sh
cmake --preset release && cmake --build --preset release
./build/release/bench/minillm_bench                   # from the repo root
./build/release/bench/minillm_bench --filter matmul   # a subset; see --help
./build/release/bench/minillm_bench --threads 1,4,10  # kernel thread scaling
```

Quote numbers from the `release` preset only. The binary refuses to run from a
sanitizer or unoptimized build. It reads the checkpoint from
`models/SmolLM2-135M/` (the oracle generator downloads it) and exits with
status 2 if that is missing.

### Reading the benchmark output

**Whole model** comes first: prefill and decode throughput in tokens/s, then
peak RSS.

- *Prefill* is one forward pass over a 128-token synthetic prompt, starting
  from an empty cache.
- *Decode* is the 64 greedy one-token steps that follow it.

The two have different bottlenecks. Prefill is compute-bound on matmul. Decode
is memory-bound: every token streams all the weights once.

**ops:: vs ref::** has one row per op, at the shape the forward pass actually
runs it with:

- `prefill.*`: 128 rows.
- `decode.*`: 1 row, attending over 192 positions.
- `last_token.*`: the LM head and argmax, which run once per pass.

`kv_proj` and `gate_up` each stand for two matmuls of that shape per layer.

| Column | Meaning |
| --- | --- |
| `ops::`, `ref::` | median time per call over the samples (5 by default) |
| `+/-` | half the spread of the samples: (max − min) / 2 / median |
| `calls` | samples × calls per sample; fast ops are batched so each sample lasts ≥ 50 ms |
| `thr` | the kernel thread count `ops::` ran with (`--threads`; `0`, the default, resolves to every hardware thread; on Apple silicon only calls big enough to gain from the efficiency cores use more than the performance cores' threads) |
| `speedup` | `ref::` / `ops::`, measured on interleaved pairs of samples, median over the pairs; > 1 means `ops::` is faster |
| `scaling` | with several `--threads` counts: `ops::` at the first count / `ops::` at `thr`, over the same interleaved samples |

Read every speedup together with its `+/-`, which grows a lot while other
jobs are running. An optimization that does not clear that noise has not been
measured.

**Runtime** times the thread pool itself: one `kernel_parallel_for` over 1024
items with a trivial body, at each `--threads` count. `runtime.parallel_for.hot`
calls back to back, as the forward pass does (about 240 calls per decode step);
`runtime.parallel_for.cold` calls after the workers have gone to sleep, so it
includes waking them.

**Machine-readable lines** close the run, one per measurement:

```
BENCH {"name":"op.decode.matmul.q_proj.ops","threads":4,"value":187.9,"unit":"us","iterations":1360,"samples":5,"min":184.0,"max":191.4}
```

| Field | Meaning |
| --- | --- |
| `threads` | the kernel thread count it was measured at: 1 for `.ref`, which never uses the pool; the largest `--threads` count for `memory.*` |
| `value` | the median |
| `iterations` | timed calls in total (timed runs, for `model.*`) |
| `samples`, `min`, `max` | the spread; absent on peak RSS, which is a single reading |

Names follow these patterns:

| Name | Unit |
| --- | --- |
| `op.<regime>.<op>.ops` / `.ref` | µs per call |
| `op.<regime>.<op>.speedup` | ratio |
| `op.<regime>.<op>.scaling` | ratio, only with several `--threads` counts |
| `model.prefill`, `model.decode` | tok/s |
| `memory.peak_rss.model` | MiB, after load + prefill + decode |
| `memory.peak_rss.process` | MiB, whole run |

`ci/run.sh bench` writes them to `build/release/bench-results.jsonl`, and CI
uploads that file as an artifact on every run, so drift can be tracked over
time.

## How it was built

Phase 0 (`3d6ac02`) wrote the build files, the nine headers in `include/`,
the reference ops and the test harness. Ten workflows then built the modules
in parallel, each owning its own files:

| | Workflow | Owned |
| --- | --- | --- |
| 01 | loader | `src/loader/` |
| 02 | tokenizer | `src/tokenizer/` |
| 03 | norm + elementwise | `src/ops/norm.cpp`, `src/ops/elementwise.cpp` |
| 04 | matmul | `src/ops/matmul.cpp` |
| 05 | rope | `src/ops/rope.cpp` |
| 06 | attention + KV cache | `src/attention/` |
| 07 | sampling | `src/sampling/` |
| 08 | runtime | `src/runtime/` |
| 09 | cli | `src/cli/` |
| 10 | bench + CI | `bench/`, `ci/`, `.github/workflows/` |

While they ran, three rules held, in priority order:

1. **`include/` was frozen.** Those nine headers were the contract between
   ten modules developed in parallel. A header that looked wrong was
   reported, not edited.
2. **`src/ops_ref/` did not change.** It is the oracle every optimization is
   judged against. A wrong reference op was a bug report, not a patch.
3. **No workflow edited a build file.** `CMakeLists.txt` already listed every
   source file any workflow would own, stubs included.

The rules were for that first wave. Later PRs changed `include/` (the thread
pool, the bf16 and Q8_0 weight formats, tensor parallelism with its two new
headers, and a few contract fixes),
`src/ops_ref/` (`e5fc729`, argmax of a NaN) and the build files.

## Status

The forward pass is assembled. `minillm` runs SmolLM2-135M end to end, and
its 64-token greedy generations match the PyTorch oracle's id for id; every
hidden state and the final logits are checked against torch layer by layer
(`tests/model/`).
