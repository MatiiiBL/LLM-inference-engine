# Speculative decoding and paged KV cache: benchmark results, 2026-12-06

Raw numbers: [`spec-paged-2026-12-06.jsonl`](spec-paged-2026-12-06.jsonl), one
`BENCH` line per measurement as the binaries print them, with a `"run"` field
added in front that names the invocation below. The tables are generated
from that file; a few figures in the text (pass times in ms, the repeated
run) come from the binaries' human-readable output.

## Setup

| | |
| --- | --- |
| Machine | Apple M4 (4 performance + 6 efficiency cores), 16 GB |
| Compiler | Apple clang 21.0.0, Release (`-O3 -DNDEBUG`), warnings as errors |
| Model | SmolLM2-135M, F32 weights unless the row says BF16; the draft is a Q8_0 copy of the same checkpoint |
| Threads | `--threads 2` (kernel threads) everywhere |
| Load | Shared machine, other sessions running: load average 3.5 to 5.8 during the runs. Every run under `nice -n 19` |
| Code | `bench/bench_spec.cpp` and `bench/bench_paged.cpp` as of commit `1555f7f` (the three greedy speculative runs used `1422409`, which differs only in how sampled runs are aggregated) |

How the numbers are aggregated:

* **Greedy runs** do the same work in every round, so every time is the
  fastest of 3 interleaved rounds (the least disturbed), and speedups are
  ratios of those fastest times. Every greedy speculative run produced the
  same ids as plain greedy decoding (the binary checks; `= plain` in its
  table).
* **Sampled runs** (temperature 0.8, top-k/top-p off) draw a different sample
  in each of 5 rounds (seeds 43 to 47, the same seed for every contender in a
  round). Times are medians over rounds, speedups are ratios of the medians,
  and acceptance is pooled over all 5 samples. The minimum would pick the
  round whose sample happened to accept the most drafts.
* **End-to-end** speedup is whole `generate()` calls (prompt passes
  included: the target's prefill and, for the Q8_0 draft, its own prefill).
  **Decode-only** subtracts those prompt passes, timed separately in the same
  round.
* Compare ratios measured in the same run, not absolute tok/s across runs:
  the load changed from run to run. The target's one-token decode pass, the
  same work in every run, measured 8.6 to 9.5 ms across the five F32 runs.
  Plain decoding at temperature 0.8 also ran 17% to 27% below greedy plain
  decoding of the same prompt; how much of that is the sampler's work per
  token and how much the load was not measured.

**How noisy is it?** The temperature-0.8 prose run was done twice with the
same seeds, a minute apart (the first run was set aside because it used an
earlier aggregation). Acceptance and tokens per pass were identical, as they
must be. Median tok/s per contender differed by up to 10% (plain 89.7 vs
87.2; n-gram k=1 86.3 vs 77.9; n-gram k=4 85.3 vs 89.3). Treat differences
under about 10% between two cells as noise.

## Commands

From the worktree root, Release build in `build/benchrel`:

```sh
nice -n 19 ./build/benchrel/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 3 --k 1,2,3,4,6,8 --prompts prose,code              # run spec-f32-greedy       55 s
nice -n 19 ./build/benchrel/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 3 --k 1,2,3,4,6,8 --prompts json                    # run spec-f32-greedy-json  34 s
nice -n 19 ./build/benchrel/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 5 --k 1,2,3,4,6,8 --prompts prose --temperature 0.8  # run spec-f32-t0.8-prose   62 s
nice -n 19 ./build/benchrel/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 5 --k 1,2,3,4,6,8 --prompts code --temperature 0.8   # run spec-f32-t0.8-code    70 s
nice -n 19 ./build/benchrel/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 5 --k 1,2,3,4,6,8 --prompts json --temperature 0.8   # run spec-f32-t0.8-json    78 s
nice -n 19 ./build/benchrel/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 3 --k 1,2,3,4,6,8 --prompts prose,code --target bf16 # run spec-bf16-greedy      50 s
nice -n 19 ./build/benchrel/bench/minillm_bench_paged --threads 2 --rounds 7 --block-sizes 16,8,32                                       # run paged-f32             33 s
nice -n 19 ./build/fix/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 5 --k 1,4 --prompts prose --temperature 0.8 --drafters q8_0  # run spec-f32-t0.8-prose-seedfix 16 s
nice -n 19 ./build/fix/bench/minillm_bench_paged --memory-only                                                                    # run paged-memory          0.1 s
nice -n 19 ./build/fix/bench/minillm_bench_paged --threads 2 --rounds 3 --decode-tokens 32 --prompt-tokens 1024 --block-sizes 16,8  # text only, 1024 context 31 s
```

`paged-memory` is the block accounting alone (Release build in `build/fix`),
rerun after a review added the scenario with a prompt off block boundaries
and made the fragmentation section draw its lengths the same way with every
standard library (it used `std::uniform_int_distribution`, whose output
libc++ and libstdc++ do not share). Its counts are exact. Every memory figure
`paged-f32` also printed came out the same; `paged-f32`'s fragmentation
lines are replaced by `paged-memory`'s.

and the JSONL from their outputs:

```sh
grep '^BENCH ' <output> | cut -c7- | sed 's/^{/{"run":"<run>",/' >> spec-paged-2026-12-06.jsonl
```

The prompts (`bench/bench_spec.cpp`): **prose** is 40 tokens of free text
about the printing press; **code** is 62 tokens of Python that repeats its
own structure; **json** is 92 tokens of JSON records that repeat their keys.
Each run generates 64 tokens.

## Speculative decoding: tokens/s

Plain decoding against speculative decoding with each drafter at k = 4 draft
tokens per step (the CLI's default `--num-draft`). F32 target, 2 threads.

| prompt | sampling | plain tok/s | Q8_0 draft tok/s | speedup | n-gram tok/s | speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 105.0 | 126.2 | 1.20x | 128.3 | 1.22x |
| code | greedy | 99.0 | 111.5 | 1.13x | 145.3 | 1.47x |
| json | greedy | 90.4 | 96.5 | 1.07x | 138.9 | 1.54x |
| prose | T=0.8 | 87.2 | 103.1 | 1.18x | 89.3 | 1.02x |
| code | T=0.8 | 72.3 | 87.5 | 1.21x | 86.0 | 1.19x |
| json | T=0.8 | 68.6 | 69.0 | 1.01x | 85.6 | 1.25x |

The best k of the sweep, per row. A maximum over six noisy cells, so it leans
optimistic:

| prompt | sampling | Q8_0: best k | speedup | n-gram: best k | speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| prose | greedy | 4 | 1.20x | 3 | 1.25x |
| code | greedy | 8 | 1.18x | 8 | 1.81x |
| json | greedy | 4 | 1.07x | 4 | 1.54x |
| prose | T=0.8 | 3 | 1.25x | 4 | 1.02x |
| code | T=0.8 | 4 | 1.21x | 8 | 1.26x |
| json | T=0.8 | 8 | 1.01x | 4 | 1.25x |

## Acceptance rate and speed against draft length k

F32 target, 2 threads. Acceptance is accepted / proposed draft tokens.
Tokens per target pass is what one verification pass yields (plain decoding
makes 1).

### Q8_0 copy of the model as the draft

Acceptance rate:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 0.94 | 0.98 | 0.96 | 0.91 | 0.90 | 0.81 |
| code | greedy | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| json | greedy | 0.97 | 0.98 | 0.94 | 0.98 | 0.90 | 0.89 |
| prose | T=0.8 | 0.98 | 0.94 | 0.96 | 0.92 | 0.94 | 0.89 |
| code | T=0.8 | 0.99 | 1.00 | 0.98 | 1.00 | 0.97 | 0.98 |
| json | T=0.8 | 0.98 | 0.97 | 0.98 | 0.97 | 0.95 | 0.92 |

Tokens per target pass:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 1.94 | 2.91 | 3.76 | 4.57 | 6.40 | 7.11 |
| code | greedy | 2.00 | 2.91 | 4.00 | 4.92 | 6.40 | 8.00 |
| json | greedy | 1.94 | 2.91 | 3.76 | 4.92 | 6.40 | 8.00 |
| prose | T=0.8 | 1.96 | 2.86 | 3.76 | 4.51 | 6.40 | 7.80 |
| code | T=0.8 | 1.99 | 2.91 | 3.90 | 4.92 | 6.40 | 8.00 |
| json | T=0.8 | 1.96 | 2.91 | 3.90 | 4.71 | 6.27 | 7.62 |

End-to-end speedup over plain decoding:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 1.01x | 1.09x | 1.18x | 1.20x | 1.19x | 1.16x |
| code | greedy | 0.97x | 1.00x | 1.11x | 1.13x | 1.11x | 1.18x |
| json | greedy | 0.94x | 0.95x | 1.03x | 1.07x | 1.02x | 1.03x |
| prose | T=0.8 | 1.05x | 1.14x | 1.25x | 1.18x | 1.16x | 1.20x |
| code | T=0.8 | 0.79x | 1.05x | 1.14x | 1.21x | 1.14x | 1.17x |
| json | T=0.8 | 0.89x | 1.00x | 1.00x | 1.01x | 1.00x | 1.01x |

Decode-only speedup:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 1.12x | 1.20x | 1.32x | 1.40x | 1.33x | 1.29x |
| code | greedy | 1.10x | 1.15x | 1.32x | 1.34x | 1.32x | 1.45x |
| json | greedy | 1.10x | 1.12x | 1.24x | 1.36x | 1.24x | 1.28x |
| prose | T=0.8 | 1.14x | 1.29x | 1.40x | 1.34x | 1.31x | 1.37x |
| code | T=0.8 | 0.90x | 1.31x | 1.37x | 1.49x | 1.36x | 1.43x |
| json | T=0.8 | 1.03x | 1.16x | 1.23x | 1.15x | 1.23x | 1.24x |

The sampled (T=0.8) rows above were measured with the Q8_0 draft's RNG
seeded exactly like the decoder's, as the CLI and the bench built them then.
That breaks the independence the rejection rule needs between a draft and
the uniform that tests it; the draft now seeds its RNG with
`splitmix64(seed)` (design §2.2). A rerun of the prose cells at k = 1 and 4
after the fix (run `spec-f32-t0.8-prose-seedfix`: same seeds, 5 rounds,
load average 2.1 to 2.6) measured acceptance 0.994 and 0.954 against 0.975
and 0.915 above, and end-to-end speedups 1.01x and 1.22x against 1.05x and
1.18x. Acceptance went up rather than down, and each run is five 64-token
samples whose texts differ once any draw differs, so the old rows were not
measurably inflated; they stand.

### n-gram prompt lookup (max_ngram 3)

Acceptance rate:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 0.59 | 0.40 | 0.37 | 0.29 | 0.25 | 0.19 |
| code | greedy | 0.68 | 0.55 | 0.59 | 0.44 | 0.57 | 0.59 |
| json | greedy | 0.76 | 0.74 | 0.59 | 0.53 | 0.36 | 0.35 |
| prose | T=0.8 | 0.20 | 0.09 | 0.07 | 0.06 | 0.04 | 0.03 |
| code | T=0.8 | 0.48 | 0.36 | 0.40 | 0.33 | 0.26 | 0.22 |
| json | T=0.8 | 0.61 | 0.40 | 0.43 | 0.43 | 0.26 | 0.25 |

Tokens per target pass:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 1.33 | 1.42 | 1.52 | 1.52 | 1.64 | 1.64 |
| code | greedy | 1.56 | 1.88 | 2.21 | 2.13 | 2.67 | 3.37 |
| json | greedy | 1.52 | 1.94 | 2.06 | 2.21 | 2.21 | 2.37 |
| prose | T=0.8 | 1.08 | 1.08 | 1.08 | 1.09 | 1.09 | 1.09 |
| code | T=0.8 | 1.33 | 1.43 | 1.78 | 1.77 | 1.98 | 2.08 |
| json | T=0.8 | 1.33 | 1.34 | 1.59 | 1.68 | 1.56 | 1.68 |

End-to-end speedup over plain decoding:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 1.18x | 1.15x | 1.25x | 1.22x | 1.17x | 1.16x |
| code | greedy | 1.26x | 1.33x | 1.53x | 1.47x | 1.61x | 1.81x |
| json | greedy | 1.27x | 1.39x | 1.46x | 1.54x | 1.33x | 1.40x |
| prose | T=0.8 | 0.89x | 0.97x | 1.01x | 1.02x | 0.87x | 0.84x |
| code | T=0.8 | 1.05x | 1.04x | 1.24x | 1.19x | 1.15x | 1.26x |
| json | T=0.8 | 1.03x | 1.02x | 1.23x | 1.25x | 0.98x | 1.19x |

Decode-only speedup:

| prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 1.20x | 1.19x | 1.30x | 1.27x | 1.20x | 1.18x |
| code | greedy | 1.32x | 1.40x | 1.69x | 1.59x | 1.79x | 2.10x |
| json | greedy | 1.34x | 1.54x | 1.65x | 1.75x | 1.45x | 1.53x |
| prose | T=0.8 | 0.88x | 0.97x | 1.01x | 1.03x | 0.86x | 0.83x |
| code | T=0.8 | 1.07x | 1.07x | 1.33x | 1.24x | 1.18x | 1.33x |
| json | T=0.8 | 1.04x | 1.06x | 1.24x | 1.27x | 0.98x | 1.20x |

### Why the speedups are smaller than the acceptance suggests

Each run first times what a pass costs, in units of the target's one-token
decode pass at the code prompt's 62-token context: v(m) is a verification
pass over m tokens (k drafts plus one), and c is one decode pass of the Q8_0
draft. Three F32 runs and the BF16 run:

| target | v(2) | v(3) | v(4) | v(5) | v(6) | v(7) | v(8) | v(9) | Q8_0 draft pass c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 1.26 | 1.37 | 1.37 | 1.44 | 1.58 | 1.76 | 1.68 | 1.84 | 0.42 |
| F32 (2nd run) | 1.17 | 1.40 | 1.38 | 1.44 | 1.53 | 1.92 | 1.82 | 2.01 | 0.48 |
| F32 (3rd run) | 1.17 | 1.34 | 1.36 | 1.40 | 1.50 | 1.91 | 1.77 | 2.06 | 0.48 |
| BF16 | 1.51 | 1.66 | 1.84 | 2.28 | 2.63 | 2.74 | 3.35 | 3.62 | 0.91 |

Verification is not free on this model: checking 8 drafts (m = 9) costs
1.8 to 2.1 decode passes with F32 weights and 3.6 with BF16. Speculative
decoding assumes a pass over k + 1 tokens costs about one decode pass,
because decode is bound by reading the weights. Here the weights are read
once either way, but an m-row pass does m times the multiply-adds: about
0.13 G per row for SmolLM2-135M, so 1.2 G for nine rows, which at two
threads is the same order of time as reading the F32 weights once (a
back-of-envelope estimate from the M4's FMA rate, not a profile). The BF16
kernel for fewer than 24 rows also widens each weight once per group of four
rows of x (`decode_rows` in `src/ops/bf16.cpp`), so its cost grows faster
with m. And the Q8_0 draft is the same size as the target, so a draft pass
costs 0.42 to 0.48 of an F32 target pass, and 0.91 of a BF16 one.

### BF16 target

BF16 is what the CLI uses by default for SmolLM2 (`--weights auto`). Its
decode pass is about twice as fast as F32's, so a same-size Q8_0 draft costs
almost as much as the target, and verification passes cost relatively more:

| prompt | plain tok/s | drafter | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 197.8 | q8_0 | 0.65x | 0.68x | 0.65x | 0.53x | 0.52x | 0.47x |
| prose | 197.8 | ngram | 0.80x | 0.80x | 0.82x | 0.74x | 0.71x | 0.63x |
| code | 151.7 | q8_0 | 0.62x | 0.66x | 0.65x | 0.63x | 0.65x | 0.64x |
| code | 151.7 | ngram | 1.02x | 1.11x | 1.22x | 1.07x | 1.20x | 1.22x |

With a BF16 target the Q8_0 draft is always slower than plain decoding
(0.47x to 0.68x). Only n-gram drafting on code still pays, up to 1.22x.

### Memory

Bytes counted exactly (weights and KV caches as allocated, KV sized for the
longest prompt + 64 tokens); peak RSS from `getrusage`.

| run | target weights MiB | target KV MiB | Q8_0 draft weights MiB | draft KV MiB | peak RSS, target alone | peak RSS, with draft |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spec-f32-greedy | 513.1 | 5.5 | 136.4 | 5.5 | 585.7 | 699.7 |
| spec-bf16-greedy | 256.6 | 5.5 | 136.4 | 5.5 | 770.6 | 770.6 |

The Q8_0 draft adds 136.4 MiB of weights and its own KV cache, +27% of an F32
target's bytes. The BF16 row's "target alone" peak RSS is not the BF16
target's own: the bench keeps the checkpoint's F32 tensors alive for the
Q8_0 draft while it converts the target to BF16, and quantizes them only
afterwards, so 770.6 MiB is F32 and BF16 weights at once (513.1 + 256.6 MiB
plus KV and scratch). The n-gram drafter adds no memory beyond the decoder's
own buffers.

## Paged KV cache: memory

Block accounting at SmolLM2's geometry (30 layers x 3 KV heads x 64 = 45 KiB
of K and V per position): the cache's own counts after the same append, fork
and commit calls a generation makes. No model runs, so these numbers do not
depend on load. The contiguous baseline is what this engine's `KVCache`
allocates (and zeroes) per sequence, 2048 positions; the bench checks its
bytes-per-position against a real `KVCache`.

The paged rows count the blocks the sequences hold once all of them are at
full length. Nothing is erased, so that is the peak: the smallest pool that
serves the batch, and so the memory a paged cache needs for it. It is not
what the bench process holds: the bench builds each pool larger than that
and writes no keys or values. (When these numbers were taken, the pool was
also zero-filled at construction, which made all of it resident at once;
it is now left uninitialized, so a block costs memory only once written.
The counts do not depend on that.)

**Parallel sampling**, 8 samples of one 256-token prompt, 128 tokens each:

| scheme | block size | KV MiB | vs exact | sharing factor |
| --- | ---: | ---: | ---: | ---: |
| contiguous KVCache, 2048 positions per sequence | - | 720.0 | 5.33x | - |
| contiguous, exact length | - | 135.0 | 1.00x | - |
| paged, no sharing | 8 | 135.0 | 1.00x | 1.00 |
| paged, fork() | 8 | 56.2 | 0.42x | 2.40 |
| paged, prefix caching | 8 | 58.7 | 0.43x | 2.30 |
| paged, no sharing | 16 | 135.0 | 1.00x | 1.00 |
| paged, fork() | 16 | 56.2 | 0.42x | 2.40 |
| paged, prefix caching | 16 | 61.2 | 0.45x | 2.21 |
| paged, no sharing | 32 | 135.0 | 1.00x | 1.00 |
| paged, fork() | 32 | 56.2 | 0.42x | 2.40 |
| paged, prefix caching | 32 | 66.1 | 0.49x | 2.04 |

**Parallel sampling, prompt off block boundaries** (run `paged-memory`): the
same with a 250-token prompt, which ends inside a block at every block size:

| scheme | block size | KV MiB | vs exact | sharing factor |
| --- | ---: | ---: | ---: | ---: |
| contiguous KVCache, 2048 positions per sequence | - | 720.0 | 5.42x | - |
| contiguous, exact length | - | 132.9 | 1.00x | - |
| paged, no sharing | 8 | 135.0 | 1.02x | 1.00 |
| paged, fork() | 8 | 58.7 | 0.44x | 2.35 |
| paged, prefix caching | 8 | 58.7 | 0.44x | 2.35 |
| paged, no sharing | 16 | 135.0 | 1.02x | 1.00 |
| paged, fork() | 16 | 61.2 | 0.46x | 2.25 |
| paged, prefix caching | 16 | 61.2 | 0.46x | 2.25 |
| paged, no sharing | 32 | 135.0 | 1.02x | 1.00 |
| paged, fork() | 32 | 66.1 | 0.50x | 2.08 |
| paged, prefix caching | 32 | 66.1 | 0.50x | 2.08 |

With the prompt on a block boundary, fork() costs 56.2 MiB at every block
size: the samples share whole blocks and nothing is copied. Off the
boundary, the first write of every sample but the last copies the shared,
partly filled block (7 copies), and that block is larger the larger the
block size: 58.7, 61.2 and 66.1 MiB at 8, 16 and 32. Prefix caching ends at
the same figures without copying: its hits stop at the last full block, and
each request computes its own partial one.

**Shared system prompt**, 16 requests, 512 shared + 32 own prompt tokens, 64
generated each:

| scheme | block size | KV MiB | vs exact | sharing factor |
| --- | ---: | ---: | ---: | ---: |
| contiguous KVCache, 2048 positions per sequence | - | 1440.0 | 3.37x | - |
| contiguous, exact length | - | 427.5 | 1.00x | - |
| paged, no sharing | 8 | 427.5 | 1.00x | 1.00 |
| paged, prefix caching | 8 | 90.0 | 0.21x | 4.75 |
| paged, no sharing | 16 | 427.5 | 1.00x | 1.00 |
| paged, prefix caching | 16 | 90.0 | 0.21x | 4.75 |
| paged, no sharing | 32 | 427.5 | 1.00x | 1.00 |
| paged, prefix caching | 32 | 90.0 | 0.21x | 4.75 |

**Mixed lengths**, 32 requests with a 300-token shared system prompt, then
16 to 128 tokens of their own, generating 16 to 512 tokens each (lengths
drawn from a fixed seed; 19,528 positions in all):

| scheme | block size | KV MiB | vs exact | sharing factor |
| --- | ---: | ---: | ---: | ---: |
| contiguous KVCache, 2048 positions per sequence | - | 2880.0 | 3.36x | - |
| contiguous, exact length | - | 858.2 | 1.00x | - |
| paged, no sharing | 8 | 863.8 | 1.01x | 1.00 |
| paged, prefix caching | 8 | 460.5 | 0.54x | 1.89 |
| paged, no sharing | 16 | 868.4 | 1.01x | 1.00 |
| paged, prefix caching | 16 | 476.0 | 0.55x | 1.84 |
| paged, no sharing | 32 | 877.5 | 1.02x | 1.00 |
| paged, prefix caching | 32 | 485.2 | 0.57x | 1.84 |

Smaller blocks share more of a prompt whose length is not a multiple of the
block size (block size 8 shares 296 of the 300 system-prompt tokens; 16 and
32 share 288) and waste less in each sequence's last block (0.7%, 1.2% and
2.2% without sharing). In every scenario the contiguous cache sized for 2048
positions holds 3.4x to 5.3x the KV bytes the sequences need.

### Internal fragmentation

32 sequences with lengths drawn uniformly from 64 to 1024 (run
`paged-memory`: 17,548 positions, lengths 104 to 999), no sharing:

| scheme | wasted slots |
| --- | ---: |
| contiguous, 1024 positions per sequence | 46.45% |
| paged, block size 1 | 0.00% |
| paged, block size 8 | 0.66% |
| paged, block size 16 | 1.46% |
| paged, block size 32 | 3.11% |
| paged, block size 64 | 5.78% |
| paged, block size 128 | 9.81% |

The contiguous row reserves 1024 positions per sequence, the longest a
sequence may be; sized for the longest length actually drawn, 999, it would
waste 45.11%.

## Paged KV cache: speed

Greedy decode, 128-token prompt then 64 tokens, F32 weights, 2 threads, 7
interleaved rounds; the ratio is the median of per-round ratios (own cache
time / paged time, so above 1 is faster than the own cache):

| cache | best tok/s | median per-round ratio vs own cache |
| --- | ---: | ---: |
| own contiguous KVCache | 95.2 | 1.000x |
| paged, block size 8 | 94.8 | 1.021x |
| paged, block size 16 | 95.0 | 1.012x |
| paged, block size 32 | 95.9 | 1.020x |

Paged decode is within 2% of the contiguous cache at every block size, inside
the noise of this machine. Prefill of a 144-token request whose first 128
tokens another request already prefilled: 219.8 ms from nothing, 27.3 ms with
a prefix-cache hit (128 positions reused, 16 computed), 8.32x faster to the
first token (median per-round ratio, range 7.4x to 8.5x over 7 rounds).

That is one short context: at 128 + 64 positions attention is a small share
of a token's work, so these runs cannot see what paged_attention's walk over
block runs costs. A shorter check at a 1024-token prompt (3 rounds, 32 decode
steps, block sizes 16 and 8, load average 2.4 to 3.6; human-readable output
only) measured 93.8 best tok/s on the own cache, 91.1 at block size 16 and
91.5 at block size 8, median per-round ratios 0.958x and 0.963x. That is
inside the noise band above, but both block sizes came out below 1, so a
few percent of overhead at long contexts is plausible and not ruled out. The
prefix-cache hit pays off more there: 1545.8 ms cold against 33.9 ms for a
1040-token request with 1024 positions reused, 45.6x.

## What the numbers say

* **n-gram drafting is the useful one here.** It costs no forward passes and
  no memory. Under greedy decoding (F32 target) it gives 1.47x to 1.81x on
  code at k = 3 to 8, 1.33x to 1.54x on JSON at k = 2 to 8, and 1.15x to
  1.25x even on prose, where SmolLM2-135M's greedy continuation repeats
  itself.
* **Sampling hurts n-gram drafting on free text.** At temperature 0.8 the
  target rarely picks the exact token a deterministic draft proposes: prose
  acceptance falls to 3% to 20%, and k = 6 or 8 is slower than plain
  decoding (0.84x to 0.87x), because each step pays for a verification pass
  of k + 1 tokens and keeps about one. Code and JSON still gain, up to 1.26x
  (code, k = 8) and 1.25x (JSON, k = 4), though not at every k (JSON at
  k = 6: 0.98x). A drafter that shrinks k after rejections would avoid the
  loss.
* **The Q8_0 copy of the target is accepted almost always (0.81 to 1.00)
  but is too expensive.** At F32 and 2 threads it gives 1.00x to 1.25x end
  to end at k = 3 to 8 (1.15x to 1.49x decode-only), and k = 1 is often
  slower than plain decoding; with the BF16 target it is a 0.47x to 0.68x
  slowdown at every k. A same-size quantized draft is the worst case for
  speculative decoding. The natural next experiment is SmolLM2-135M drafting
  for SmolLM2-360M or 1.7B, which `DraftModel` supports unchanged.
* **The paged cache costs nothing measurable in decode speed at a short
  context** (128-token prompt, 64 decode steps; at 1024 tokens a shorter
  check measured 0.96x at block sizes 8 and 16, inside the noise) and,
  with prefix sharing, needs a pool of 0.21x to 0.57x the KV bytes of
  exact-length contiguous caches in these scenarios, and 6% to 17% of what
  per-sequence 2048-position caches reserve. Block size 16 wastes 1.5% of
  the slots it allocates on lengths drawn from 64 to 1024, against 46% for
  contiguous caches of 1024 positions, the longest a sequence may be.
