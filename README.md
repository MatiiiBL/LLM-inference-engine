# minillm

**A from-scratch Llama-architecture LLM inference engine in C++20 whose
greedy generations match PyTorch token for token, with every optimized
kernel checked against a scalar reference and the reference against torch.**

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
include/minillm/   the frozen interfaces — eleven headers, no implementation
src/ops_ref/       naive scalar reference ops (the in-repo oracle)
src/ops/           the optimized kernels
src/speculative/   speculative decoding: the decoder and two drafters
src/attention/     attention, the KV cache, and the paged KV cache
oracle/            generate.py: the PyTorch golden data
bench/             minillm_bench: ops:: vs ref::, prefill/decode tok/s, peak RSS;
                   minillm_bench_spec, minillm_bench_paged; results/
design/            write-ups that are tracked: speculative decoding, paged KV
ci/                run.sh: the whole CI pipeline as one local command
docs/              ARCHITECTURE.md and one file per workflow
```

Read `docs/ARCHITECTURE.md` before writing any code. It
has the data flow of a forward pass, every layout convention, and the tolerance
policy.

> `docs/` is **local-only and not committed** (see `.gitignore`). If you cloned
> this repo and `docs/` is missing, that is why — ask whoever set it up for a
> copy.

## Results

Target: SmolLM2-135M (30 layers, hidden 576, vocab 49152).

- **Exact greedy decoding.** 64-token greedy generations match the PyTorch
  fp32 oracle id for id on all 3 oracle prompts; all 31 hidden states and the
  final logits are checked against torch layer by layer (`tests/model/`).
- **Logits within 5.1e-5 of torch** (max abs error, worst prompt; measured in
  the `release` preset, `tests/common/tolerances.h`).
- **Weights in 538 → 269 → 143 MB** for `f32` → `bf16` → `q8_0`. `bf16` is
  lossless for this checkpoint; `q8_0` costs a mean KL divergence from the
  fp32 engine of 7.71e-3 / 2.89e-3 / 1.86e-3 nats per position on the oracle
  prompts / a prose corpus / a code corpus, within its budget.
- **Loads in 0.15 s** (bf16 weights, up to 10 threads), per the load banner
  under [Running](#running).
- **Speculative decoding with an exact rejection rule.** Sampled output has
  plain sampling's distribution: chi-square tests against the enumerated
  exact distribution pass in 9 configurations, 20,000–40,000 runs each.
  Greedy output is plain greedy decoding's, and torch's, on every oracle
  prompt for k ∈ {1, 2, 4, 8} (up to argmax near-ties of ~1e-4). N-gram
  drafting runs code up to **1.81x** faster (greedy, f32 weights, 2
  threads). A q8_0 copy of the model drafting for itself gives at most 1.25x
  with f32 weights and is slower with bf16 weights (0.47x–0.68x).
  [Speculative decoding](#speculative-decoding).
- **Paged KV cache with prefix sharing** (vLLM-style block tables,
  copy-on-write, prefix caching). Its passes give the same logits as the
  contiguous cache, bit for bit. With a shared prompt the pool needs
  **0.21x–0.57x** the KV bytes of exact-length contiguous caches. Block size
  16 wastes 1.46% of slots, where contiguous caches reserving 1024 positions
  waste 46.45%. Decode runs within 2% of the contiguous cache at a short
  context. A prefix-cache hit cuts time to first token 8.3x for a 144-token
  request. [Paged KV cache](#paged-kv-cache).

Throughput (prefill/decode tok/s, per-op speedups over the reference, peak
RSS) is measured by `minillm_bench`; see [Benchmarks](#benchmarks). The
write-up of the last two, with diagrams, the exactness argument, the tests
and every table, is
[`design/spec-decoding-and-paged-kv.md`](design/spec-decoding-and-paged-kv.md).

## Tech stack

- C++20, CMake presets + Ninja; warning-free under `-Wall -Wextra -Wpedantic`
- Kernels: hand-written fp32 / bf16 / Q8_0 matmuls, RMSNorm, RoPE, attention
  (online softmax, paired prefill rows, split-K for long decode rows) with an
  f32 or bf16 KV cache, sampling, and a custom thread pool
- Decoding: speculative decoding (a draft model or n-gram prompt lookup), a
  paged KV cache with copy-on-write forks and prefix caching
- Testing: doctest, ASan + UBSan and TSan builds, PyTorch/transformers golden
  data (`oracle/generate.py`)
- Loading: in-repo safetensors loader and tokenizer; nlohmann/json for
  `config.json`, the safetensors header and `tokenizer.json`
- CI: GitHub Actions on Linux (GCC) and macOS (AppleClang)

## Requirements

- CMake >= 3.24, Ninja, a C++20 compiler (AppleClang 21 / Clang 16 / GCC 13+)
- Python 3.10+ for the oracle generator
- `ccache` is used automatically if it is on `PATH`

doctest and nlohmann/json are fetched by CMake. There are no other
dependencies and there will not be any.

## Build and test

```sh
cmake --preset asan            # configure
cmake --build --preset asan    # build
ctest --preset asan            # test
```

Four presets, each with a matching build and test preset:

| Preset | What it is | When |
| --- | --- | --- |
| `debug` | `-O0 -g`, no sanitizer | in a debugger |
| `asan` | `-O2 -g`, ASan + UBSan, UB aborts | **the default** — develop here |
| `tsan` | `-O2 -g`, ThreadSanitizer | anything threaded |
| `release` | `-O3 -DNDEBUG` | the only preset to quote timings from |

Build trees go in `build/<preset>/`. The build must be **warning-free**:
`-Wall -Wextra -Wpedantic` everywhere, and a warning is treated as a bug.

Run one module's tests directly for a faster loop:

```sh
./build/asan/tests/test_matmul              # all cases
./build/asan/tests/test_matmul -ts="*rope*" # a subset (doctest flags)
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
the format and why `auto` chose it:

```
minillm: loaded models/SmolLM2-135M (llama, 30 layers, hidden 576, vocab 49152) in 0.15 s; bf16 weights (auto: exact in bf16), 269.1 MB; up to 10 threads, 4 for small calls
```

`--kv-cache bf16` (default `f32`) stores the model's own KV cache in bf16:
23 KB instead of 46 KB per position for SmolLM2-135M. Unlike `--weights bf16`
it rounds every key and value once, when it is stored, so the output can
differ from f32's. Attention widens them back exactly and computes in f32.
Against an f32 cache, teacher-forced over the oracle prompts and their greedy
continuations, it measured on arm64 a mean KL of 1.0e-5 nats per position,
with the same argmax at all 218 positions. On x86-64 it measured 9.4e-6 with
one of the 218 argmaxes changed, and one prompt's free-running greedy output
leaves f32's after 60 of its 64 tokens. The gate allows 2 of 218
(`tol::kBf16Kv` in `tests/common/tolerances.h`). The paged KV cache stays
f32.

## Speculative decoding

`--draft` turns on speculative decoding (Leviathan et al., 2023). A drafter
proposes up to `--num-draft` tokens. The model scores all of them in one
forward pass, and a rejection rule keeps a prefix of them plus one token of
the model's own.

| Flag | Values | Default | Meaning |
| --- | --- | --- | --- |
| `--draft` | `none`, `q8_0`, `ngram` | `none` | `q8_0`: a q8_0 copy of the loaded model drafts (143 MB more). `ngram`: prompt lookup, which proposes what followed the context's last few tokens earlier in it, with no model and no extra memory |
| `--num-draft` | 1 to 31 | 4 | draft tokens per step, k |
| `--ngram` | ≥ 1 | 3 | with `--draft ngram`: the longest n-gram looked up first, then shorter ones down to 1 |

What it guarantees:

- **Sampling** (`--temperature` > 0): the output has exactly the
  distribution plain sampling has, whatever the drafter proposes. It does
  not reproduce a plain run's ids for the same `--seed`, because it consumes
  the RNG differently.
- **Greedy**: the ids are plain greedy decoding's, except where the top two
  logits are within about 1e-4. There the verification pass, which sums in
  a different order than a one-token pass, could pick the other one. No
  test or benchmark run has hit such a case.

A startup line names the drafter, and the run ends with its statistics.
For example, with `--weights f32 --threads 2 --max-tokens 48 --draft ngram`
on a 39-token Python prompt, where the continuation was byte for byte that
of the same run without `--draft`:

```
minillm: speculative decoding: up to 4 draft tokens per step, from n-gram prompt lookup, n-grams of 3 tokens down to 1
...
minillm: speculative decoding: 30 of 58 draft tokens accepted (51.7%), 2.67 tokens per verification pass, 19 target passes, 0 draft passes
```

Whether it pays depends on the weights. These are end-to-end speedups over
plain decoding, SmolLM2-135M, 2 threads, 64 tokens:

| Drafter | f32 weights, greedy, k = 4 | f32, best cell of the k ∈ {1, 2, 3, 4, 6, 8} sweep | bf16 weights (the default), greedy |
| --- | --- | --- | --- |
| `ngram` | 1.22x prose, 1.47x code, 1.54x JSON | 1.81x (code, k = 8) | 0.63x–0.82x prose, 1.02x–1.22x code |
| `q8_0` | 1.20x prose, 1.13x code, 1.07x JSON | 1.25x (prose, temperature 0.8, k = 3) | 0.47x–0.68x |

With the default bf16 weights, `--draft ngram` pays on output that repeats
its context, such as code or structured data. Under sampling it rarely
matches free text, and large k gets slower than plain decoding (0.84x at
k = 8 on prose, temperature 0.8). The q8_0 drafter pays only with f32
weights. A draft the same size as the model is the worst case for
speculative decoding, and checking k drafts in one pass costs more than one
decode pass on this CPU (1.8–2.1 passes for 8 drafts with f32 weights). The
write-up has the full tables, the exactness argument, and the tests:
[`design/spec-decoding-and-paged-kv.md`](design/spec-decoding-and-paged-kv.md).

## Paged KV cache

`PagedKVCache` (`include/minillm/paged_kv_cache.h`) stores keys and values
in fixed-size blocks drawn from one preallocated pool, as vLLM does. Each
sequence maps its positions to blocks through a block table. It holds
`ceil(length / block_size)` blocks instead of a `max_seq_len` reservation,
and sequences share blocks by reference count:

- `fork(seq)` shares every block and copies nothing. The first write into a
  shared block copies it (copy-on-write).
- With prefix caching on, full blocks are indexed by the tokens they hold.
  `create_with_prefix(prompt)` reuses the longest cached prefix, matched
  token for token, so its keys and values are not computed again.

It is a library feature; the CLI keeps the contiguous cache. A model runs a
pass against one sequence of the cache:

```cpp
PagedKVCache cache = PagedKVCache::for_model(model.config(), /*block_size=*/16,
                                             /*n_blocks=*/1024, /*prefix_caching=*/true);
const SeqId a = cache.create_with_prefix(prompt);  // starts with a cached prefix, if any
const std::int64_t m = cache.length(a);            // positions reused
std::span<const float> logits = model.forward(cache, a, std::span(prompt).subspan(m), m);
const SeqId b = cache.fork(a);                     // shares a's blocks
```

A paged pass gives the same logits as the contiguous cache, bit for bit,
because paged attention shares one kernel with `ops::attention`. Measured
on SmolLM2-135M (memory by block accounting at 45 KiB per position; speed
at 2 threads):

| | |
| --- | --- |
| KV memory, 16 requests sharing a 512-token prompt | 90.0 MiB paged with prefix caching; 427.5 MiB contiguous at exact length, 1440 MiB at 2048 positions each |
| KV memory, 32 mixed-length requests sharing a 300-token prompt | 0.54x–0.57x of exact-length contiguous (block sizes 8–32) |
| Wasted slots, 32 sequences of 64–1024 tokens | 1.46% at block size 16; 46.45% for contiguous caches of 1024 positions |
| Decode speed against the contiguous cache | 1.01x–1.02x at 192 positions (within noise); 0.96x at 1024 in a shorter check |
| Time to first token with a prefix-cache hit | 8.32x faster for a 144-token request with 128 positions cached; 45.6x for 1040 with 1024 cached |

The Model still allocates its own contiguous cache for `max_seq_len`
positions. For paged-only use, construct it with a small `max_seq_len`,
which then bounds only one pass's tokens.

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
`attn_implementation="eager"`, and writes ~215 files into `oracle/data/`:

| Directory | What |
| --- | --- |
| `ops/` | inputs and torch outputs for every op in `ops.h`, at toy shapes and at the model's real shapes |
| `tokenizer/` | 26-case edge-case corpus with token ids, with and without special tokens |
| `weights/` | per-layer-type samples: shape, stored dtype, first 16 values, fp32 sum |
| `attention/` | layers 0 and 15 stage by stage: q/k/v projections, post-RoPE q/k, attention output, o_proj |
| `model/` | 3 prompts: input ids, all 31 hidden states, logits, 64-token greedy generation |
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
- The benchmark exiting non-zero.

A second job, `fresh clone, no oracle`, runs the three commands from
[Build and test](#build-and-test) verbatim, with no oracle and no caches. It
checks that the oracle checks skip there instead of failing.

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

Read every speedup together with its `+/-`. An op that has not been optimized
yet forwards `ops::` to `ref::`, so its true speedup is exactly 1.00x. Whatever
its row shows is therefore the noise floor: about ±1% on a quiet machine, and a
lot more while other jobs are running. An optimization that does not clear the
noise floor has not been measured.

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

### Speculative decoding and paged KV benchmarks

Two more executables print the same `BENCH` lines. They are run by hand,
not by `ci/run.sh`, and like `minillm_bench` they refuse sanitizer and
unoptimized builds. The machine they ran on was shared, so these are the
commands behind the published numbers, niced and at 2 threads:

```sh
nice -n 19 ./build/release/bench/minillm_bench_spec --threads 2 --k 1,2,3,4,6,8 --prompts prose,code
nice -n 19 ./build/release/bench/minillm_bench_spec --threads 2 --k 1,2,3,4,6,8 --prompts code --temperature 0.8 --rounds 5
nice -n 19 ./build/release/bench/minillm_bench_spec --threads 2 --k 1,2,3,4,6,8 --prompts prose,code --target bf16
nice -n 19 ./build/release/bench/minillm_bench_paged --threads 2 --rounds 7 --block-sizes 16,8,32
nice -n 19 ./build/release/bench/minillm_bench_paged --memory-only   # block accounting, no model run
```

- `minillm_bench_spec` times plain decoding against speculative decoding
  with each drafter at each k, in interleaved rounds. It reports tok/s and
  speedup, acceptance, tokens per target pass, and the cost of a
  verification pass and of a draft pass relative to a decode pass. It also
  reports the memory a draft adds, and checks every greedy speculative
  run's ids against plain decoding's.
- `minillm_bench_paged` reports KV memory against contiguous caches,
  fragmentation against block size, paged decode speed against the
  model's own cache, and prefix-hit prefill.

The results of 2026-12-06 are in
[`bench/results/spec-paged-2026-12-06.md`](bench/results/spec-paged-2026-12-06.md)
(tables, method and noise) and the `.jsonl` next to it (raw lines).

The base-vs-new night run for the attention pairing, split-K and BF16 KV
cache work is in
[`bench/results/perf-2026-12-06.md`](bench/results/perf-2026-12-06.md)
(charts, raw logs, and which gains survived the noise).

## Working on a module

Each module is owned by one workflow with its own file in
`docs/workflows/` listing the files it owns, the oracle data
it tests against, and its done criteria. These are local-only, as noted above.

| | Workflow | Owns |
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

Three rules, in priority order:

1. **`include/` is frozen.** Those eleven headers are the contract between
   the modules developed in parallel. If one looks wrong, stop and report it
   instead of editing it.
2. **`src/ops_ref/` never changes.** It is the oracle every optimization is
   judged against. If a reference op is wrong, that is a bug report, not a
   patch.
3. **No workflow edits a build file.** `CMakeLists.txt` already lists every
   source file any workflow will own, stubs included.

You may freely add private headers and sources inside your own
`src/<module>/` directory.

## Status

The forward pass is assembled. `minillm` runs SmolLM2-135M end to end, and
its 64-token greedy generations match the PyTorch oracle's id for id; every
hidden state and the final logits are checked against torch layer by layer
(`tests/model/`).

Speculative decoding (`--draft`) and the paged KV cache (a library API) are
built on that pass and tested against it (`tests/speculative/`,
`tests/paged_kv/`). The only checkpoint used so far is SmolLM2-135M, so the
draft model is a q8_0 copy of the model itself. A smaller draft for a larger
target, such as SmolLM2-135M drafting for SmolLM2-360M, is the next
experiment; see
[`design/spec-decoding-and-paged-kv.md`](design/spec-decoding-and-paged-kv.md)
§6.
