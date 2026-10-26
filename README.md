# minillm

A small LLM inference engine in C++20. Target model:
[HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
(Llama architecture, safetensors weights). Compute is fp32 throughout. Weights
are fp32 too by default, or 8-bit [Q8_0](#q8_0-weights) with `--weights q8_0`.

Correctness over speed. Every kernel exists twice: a naive scalar reference
that is checked against PyTorch, and an optimized version that is checked
against the reference. Nothing gets faster before it is right.

```
include/minillm/   the frozen interfaces — nine headers, no implementation
src/ops_ref/       naive scalar reference ops (the in-repo oracle)
src/ops/           the optimized kernels
oracle/            generate.py: the PyTorch golden data
bench/             minillm_bench: ops:: vs ref::, prefill/decode tok/s, peak RSS
ci/                run.sh: the whole CI pipeline as one local command
docs/              ARCHITECTURE.md and one file per workflow
```

Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before writing any code. It
has the data flow of a forward pass, every layout convention, and the tolerance
policy.

> `docs/` is **local-only and not committed** (see `.gitignore`). If you cloned
> this repo and `docs/` is missing, that is why — ask whoever set it up for a
> copy.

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
| `model_q8_0/` | the same, with every projection and the embedding replaced by its Q8_0 round trip |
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
- The benchmark exiting non-zero, which includes a failed
  [Q8_0 quality gate](#the-q8_0-quality-gate).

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
./build/release/bench/minillm_bench --filter q8_0     # only the Q8_0 rows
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
| `thr` | the kernel thread count `ops::` ran with (`--threads`; `0`, the default, resolves to the hardware thread count) |
| `speedup` | `ref::` / `ops::`, measured on interleaved pairs of samples, median over the pairs; > 1 means `ops::` is faster |
| `scaling` | with several `--threads` counts: `ops::` at the first count / `ops::` at `thr`, over the same interleaved samples |

Read every speedup together with its `+/-`. An op that has not been optimized
yet forwards `ops::` to `ref::`, so its true speedup is exactly 1.00x. Whatever
its row shows is therefore the noise floor: about ±1% on a quiet machine, and a
lot more while other jobs are running. An optimization that does not clear the
noise floor has not been measured.

**Q8_0 vs F32** has one row per matmul shape, `ops::matmul` on Q8_0 weights
against the same weights in F32, interleaved. Unlike the table above, each
call reads the next of 30 matrices of its shape, one per layer, so the weights
stream from memory as they do in a forward pass. `speedup` is f32 / q8_0; Q8_0
reads 3.76x fewer bytes, so that is the ceiling. `GB/s` is weight bytes read
per second.

**Whole model, Q8_0 weights** runs the quantized model, each run paired with
an F32 run at the same thread count; `speedup` is the median ratio within the
pairs. It also prints the resident weight bytes of both formats.

**The Q8_0 quality gate** closes the run; see
[below](#the-q8_0-quality-gate).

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
| `op.<regime>.matmul_q8_0.<op>.ops` / `.f32` | µs per call, Q8_0 / F32 weights |
| `op.<regime>.matmul_q8_0.<op>.speedup` | ratio, f32 / q8_0 |
| `model.prefill`, `model.decode` | tok/s |
| `model.prefill.q8_0`, `model.decode.q8_0` | tok/s |
| `model.prefill.q8_0.speedup`, `model.decode.q8_0.speedup` | ratio, q8_0 / f32 tok/s |
| `memory.peak_rss.model` | MiB, after load + prefill + decode |
| `memory.peak_rss.process` | MiB, whole run |
| `memory.weights.f32`, `memory.weights.q8_0` | MiB of resident weights |
| `quality.q8_0.kl.<set>` | nats, mean KL per position (see below) |

`ci/run.sh bench` writes them to `build/release/bench-results.jsonl`, and CI
uploads that file as an artifact on every run, so drift can be tracked over
time.

## Q8_0 weights

```sh
./build/release/src/minillm --model models/SmolLM2-135M --prompt "Once upon a time" \
    --weights q8_0 --threads 4
```

`--weights q8_0` quantizes the weights at load time to Q8_0, llama.cpp's
format: blocks of 32 int8 values with one fp16 scale, 34 bytes per block.
Every linear projection and the embedding are quantized; the embedding is
also the tied LM head, so it is quantized once and used for both. The norm
weights stay fp32. Resident weights drop from 538 MB to 143 MB, and each
decoded token reads 3.76x fewer bytes.

Only the weights are quantized. Activations stay fp32, and a Q8_0 weight
stands for exactly the fp32 matrix of its `q * d` values
(`include/minillm/ops.h`). The quantized model is therefore an ordinary fp32
model with slightly different weights, which keeps the repo's correctness rule
intact:

1. **Format, bitwise.** `quantize_q8_0` (`include/minillm/loader.h`) is
   specified exactly, and its tests hold it to an independent copy byte for
   byte, plus the round-trip bound (`|x − q·d| ≤ d/2`) on all 4.2 million
   blocks of the checkpoint.
2. **Kernels, within `tol::kMatmul`.** `ops::matmul` and `ops::embedding` on
   Q8_0 weights against their `ref::` versions.
3. **Model, to the token.** `oracle/generate.py` runs torch on the same
   quantized weights (`model_q8_0/`). The engine matches every hidden state
   and the logits within the fp32 path's tolerances, and all 3 × 64 greedy
   tokens id for id.
4. **Format quality, against fp32.** The quality gate below.

Q8_0 does not reproduce the fp32 model's output. On prompt 2 the greedy
continuations part at token 20, where fp32's top two logits are 0.11 apart.

### Speed

Measured on the development machine (M4, 4 performance + 6 efficiency cores)
with `minillm_bench`, release preset. Q8_0 / F32 ratios come from interleaved
runs.

| `--threads` | F32 decode | Q8_0 decode | Q8_0 / F32 |
| --- | --- | --- | --- |
| 1 | 91 tok/s | 133 tok/s | 1.51x |
| 4 | 126 tok/s | 322 tok/s | 2.59x |
| 10 (the default) | 141 tok/s | 270 tok/s | 1.94x |

Decode with fp32 weights is memory-bound: every token streams all the
weights. The Q8_0 decode kernel converts int8 to fp32 in registers, about 20 G
weights/s per performance core, so one thread is compute-bound below memory
speed. With four threads it reads at 60–70 GB/s, near the machine's limit.
On this machine Q8_0 decodes fastest at `--threads 4`: the efficiency cores
slow the per-matmul barriers more than they add. Prefill is compute-bound,
and it runs at fp32 speed (0.95–1.1x): each 4-row weight panel is
dequantized once into L1 and fed to the fp32 kernel.

### The Q8_0 quality gate

`minillm_bench` ends by running the fp32 and Q8_0 models teacher-forced over
`bench/quality/ids.txt` (4026 positions). It reports the mean
KL(p_fp32 ‖ p_q8_0) of the next-token distributions per set:

| Set | What | Measured | Threshold |
| --- | --- | --- | --- |
| `oracle` | the 3 oracle prompts and their 64 greedy fp32 tokens | 7.71e-3 | 1.0e-2 |
| `prose` | three public-domain passages, `bench/quality/text/` | 2.89e-3 | 4.0e-3 |
| `code` | `src/ops/matmul.cpp` as of `a4bb4c0` | 1.86e-3 | 2.5e-3 |

A set over its threshold makes the benchmark exit 1, which fails CI. The
thresholds are about 1.3x the measured values. A quantizer that truncates
instead of rounding exceeds them by 2.8–3.4x, while kernel reassociation moves
KL by about 1e-8. Only a change to the format or the quantizer can trip the
gate. `bench/quality/make_ids.py` regenerates the ids. The design behind all
of this is proposal 14 (`docs/proposals/14-q8_0.md`, local-only like the rest
of `docs/`).

## Working on a module

Each module is owned by one workflow with its own file in
[`docs/workflows/`](docs/workflows/) listing the files it owns, the oracle data
it tests against, and its done criteria. These are local-only, as noted above.

| | Workflow | Owns |
| --- | --- | --- |
| 01 | [loader](docs/workflows/01-loader.md) | `src/loader/` |
| 02 | [tokenizer](docs/workflows/02-tokenizer.md) | `src/tokenizer/` |
| 03 | [norm + elementwise](docs/workflows/03-norm-elementwise.md) | `src/ops/norm.cpp`, `src/ops/elementwise.cpp` |
| 04 | [matmul](docs/workflows/04-matmul.md) | `src/ops/matmul.cpp` |
| 05 | [rope](docs/workflows/05-rope.md) | `src/ops/rope.cpp` |
| 06 | [attention + KV cache](docs/workflows/06-attention-kv.md) | `src/attention/` |
| 07 | [sampling](docs/workflows/07-sampling.md) | `src/sampling/` |
| 08 | [runtime](docs/workflows/08-runtime.md) | `src/runtime/` |
| 09 | [cli](docs/workflows/09-cli.md) | `src/cli/` |
| 10 | [bench + CI](docs/workflows/10-bench-ci.md) | `bench/`, `ci/`, `.github/workflows/` |

Three rules, in priority order:

1. **`include/` is frozen.** Those nine headers are the contract between ten
   modules developed in parallel. If one looks wrong, stop and report it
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
(`tests/model/`). The same holds with `--weights q8_0` against a torch model
on the same quantized weights, which decodes 2.6x faster at 4 threads in a
quarter of the memory.
