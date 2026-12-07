# Speculative decoding and a paged KV cache

This is the write-up of two features built on minillm's fp32 forward pass
for SmolLM2-135M, whose greedy generations match PyTorch's id for id:

* **Speculative decoding** with a rejection rule that keeps the output
  distribution exactly that of plain sampling. There are two drafters: a
  Q8_0 copy of the model and model-free n-gram prompt lookup.
* **A vLLM-style paged KV cache**: block tables, copy-on-write forks, and
  automatic prefix caching, with memory and fragmentation measured against
  the engine's contiguous cache.

It covers the algorithms, the argument for exactness, the tests that check
each claim, the measurements, and what the measurements do not show. Every
number below comes from the tests on this branch or from
[`bench/results/spec-paged-2026-12-06.md`](../bench/results/spec-paged-2026-12-06.md)
(raw lines in the `.jsonl` next to it). The note began as the design of the
header commit (`266d8c4`). The code cites its section numbers, so they are
kept: §2 speculative decoding, §3 the paged cache, §4 tests, §5 benchmarks.

`docs/` is local-only (gitignored), so this note lives in `design/`, which is
tracked.

---

## Summary

SmolLM2-135M on an Apple M4, 2 kernel threads, under `nice -n 19` on a
shared machine. Speedups are ratios measured in the same interleaved rounds.

| Claim | Result | Evidence |
| --- | --- | --- |
| Sampled speculative output has plain sampling's distribution | chi-square at a 1e-6 false-failure level passes in all 9 drafter / filter / penalty configurations, 20,000–40,000 runs each, against the enumerated exact distribution | §4.1 |
| Greedy speculative output is plain greedy decoding's | the same ids as plain greedy and as torch on the 3 oracle prompts, k ∈ {1, 2, 4, 8}, both drafters; the same ids in every greedy benchmark run. Guaranteed only up to argmax near-ties of about 1e-4 (§2.3) | §2.3, §4.1 |
| Best speedup | n-gram drafting, code, greedy: **1.81x** end to end at k = 8, 1.47x at k = 4 (F32 weights) | §5.3 |
| Q8_0 copy of the model as its own draft | accepted 81–100% of the time, but 0.79x–1.25x with F32 weights and **0.47x–0.68x** with BF16 weights (the CLI default) | §5.3, §5.5 |
| Why the gains are modest | verifying 8 drafts costs 1.84–2.06 decode passes (F32) or 3.62 (BF16), not ~1; a same-size Q8_0 draft pass costs 0.42–0.48 (F32) or 0.91 (BF16) of a target pass | §5.4 |
| Paged passes | bit for bit the logits of the contiguous cache (tested on SmolLM2, including forks and prefix hits) | §3.6, §4.2 |
| Paged decode speed | 1.012x–1.021x of the contiguous cache at a 192-position context (noise); 0.96x at 1024 in a shorter check | §5.9 |
| KV memory with prefix sharing | a pool of **0.21x–0.57x** the bytes of exact-length contiguous caches, and 6–17% of 2048-position reservations | §5.7 |
| Internal fragmentation | 1.46% of slots wasted at block size 16, against 46.45% for contiguous caches of 1024 positions | §5.8 |
| Prefix-cache hit | time to first token 8.32x shorter for a 144-token request with 128 positions cached; 45.6x for 1040 with 1024 cached | §5.9 |

In short: sampled output is exact in distribution, greedy output matched
plain decoding in every run, paged passes are bit-exact, and the memory
results are what paging promises. The speedups are modest. This is a 135M
model on a CPU drafting for itself, which is close to the worst case for
speculative decoding (§6).

---

## 1. Scope

| Piece | What | Where |
| --- | --- | --- |
| Verification pass | `Model::forward_all`: logits for every token of a pass, at most `kMaxForwardAllTokens = 32` | `model.h`, `src/model/model.cpp` |
| Exact distributions | `Sampler::distribution`, `sample_from`, `uniform` | `sampler.h`, `src/sampling/sampler.cpp` |
| Speculative decoding | `verify_draft_token`, `DraftSource`, `DraftModel`, `NgramDraft`, `SpeculativeDecoder`, stats | `speculative.h`, `src/speculative/` |
| Paged KV cache | `BlockAllocator`, `PagedKVCache` (block tables, fork, copy-on-write, prefix caching, stats), `paged_attention` | `paged_kv_cache.h`, `src/attention/` |
| Paged passes | `Model::forward` / `forward_all` taking `(PagedKVCache&, SeqId, ...)` | `model.h`, `src/model/paged_forward.cpp` |
| CLI | `--draft none\|q8_0\|ngram`, `--num-draft`, `--ngram` | `src/cli/` |
| Benchmarks | `minillm_bench_spec`, `minillm_bench_paged` | `bench/` |

The only checkpoint on this machine is SmolLM2-135M. So the draft model is a
**Q8_0 copy of SmolLM2-135M** drafting for the F32 or BF16 target, next to
the model-free **n-gram (prompt lookup) drafter**. Nothing in the API
assumes this: `DraftModel` takes any `Model` whose vocabulary matches the
target's. SmolLM2-135M drafting for SmolLM2-360M would work unchanged once
that checkpoint is downloaded.

Out of scope:

* batching several sequences into one pass
* preemption and swapping
* speculative decoding *on* the paged cache: the decoder uses the target's
  own cache

The paged cache runs one sequence per pass, like the rest of the engine. Its
value here is memory: block-granular allocation, prefix sharing, and
measuring both.

---

## 2. Speculative decoding

### 2.1 State and one step

Between steps, the context `x[0, N)` is the prompt plus every generated token.
The target's cache holds positions `[0, N - 1)`: every token but the last.

```mermaid
sequenceDiagram
  participant Dec as SpeculativeDecoder
  participant Dr as Drafter
  participant T as Target model
  participant S as Sampler, the decoder RNG
  Note over Dec,T: context x of N tokens, target cache holds positions 0 to N-2
  Dec->>Dr: propose(x, k)
  Dr-->>Dec: drafts d1..dk and the distributions q1..qk they were drawn from
  Dec->>T: forward_all of x[N-1], d1..dk, starting at position N-1
  T-->>Dec: k+1 rows of logits from one pass over the weights
  loop i = 1..k, until the first rejection
    Dec->>S: p_i = distribution(row i-1, history x + d1..d(i-1))
    S-->>Dec: d_i accepted with probability min(1, p_i(d_i) / q_i(d_i)), else a replacement from max(p_i - q_i, 0)
  end
  opt every draft accepted
    Dec->>S: bonus token from p_(k+1)
  end
  Dec->>T: kv_cache().set_seq_len(N + j), j = drafts accepted
  Note over Dec: j + 1 tokens emitted for one target pass
```

The same step, as data:

```
context x[0, N)   = prompt + every generated token
target cache      = positions [0, N - 1)        (all but the last token)

                draft                          target (one pass)
 x[N-1] ──► d1 ──► d2 ──► ... ──► dk      forward_all([x[N-1], d1..dk], N-1)
            q1     q2             qk           │      │            │
                                              p1     p2   ...     pk+1
 accept d_i  with prob min(1, p_i(d_i) / q_i(d_i)), i = 1, 2, ...
 first reject at i:  emit d_1..d_{i-1}, then x' ~ norm(max(p_i - q_i, 0))
 all accepted:       emit d_1..d_k, then the bonus x' ~ p_{k+1}
 rewind target cache to N + j  (j = drafts accepted)
```

One step emits `j + 1` tokens for one target pass. The rollback is just a
length. The cache already holds correct keys for positions `[0, N + j)`,
and the next pass overwrites the positions of rejected drafts
(`Model::forward` with a `start_pos` below the cache length, or
`kv_cache().set_seq_len`). The `model.h` contract for `forward()` says so.

The step's details:

* `k' = min(num_draft, tokens still wanted - 1, room in the cache)`. With
  `k' <= wanted - 1`, a step never produces more tokens than wanted. So
  `max_tokens` never cuts a step short (only eos can), and verification never
  writes past position `prompt + max_tokens - 2`. The target is sized exactly
  as for plain generation.
* The prefill feeds `prompt[0, N-1)`, and the first step feeds the prompt's
  last token with the first drafts. Every step then has the same shape, and
  a one-token prompt needs no special case.
* Row `i` of the verification pass is processed with history
  `x + d_1..d_i`. That is what plain sampling's repetition penalty would see
  at that position.
* If the drafter proposes nothing (`NgramDraft` without a match), the step is
  a plain decode step: `forward_all` of one token and the bonus draw.

### 2.2 Why the output is exact

**One position.** The target's distribution is `p` and the drafter's is `q`.
The draft token is `d ~ q`, and `u ~ U[0, 1)` is independent of `d`. The rule
accepts `d` iff `u · q(d) < p(d)`, which happens with probability
`min(1, p(d)/q(d))`. Otherwise it draws from the residual
`r = max(p - q, 0) / Z`, where `Z = Σ_y max(p(y) - q(y), 0)`. Then

```
P(emit x) = q(x) · min(1, p(x)/q(x))  +  P(reject) · r(x)
          = min(p(x), q(x))           +  (1 - Σ_y min(p(y), q(y))) · r(x)
```

Since `Σ_y min(p, q) + Σ_y max(p - q, 0) = Σ_y p(y) = 1`, the rejection
probability `1 - Σ min(p, q)` is exactly `Z`. The second term is therefore
`max(p(x) - q(x), 0)`, and

```
P(emit x) = min(p(x), q(x)) + max(p(x) - q(x), 0) = p(x).
```

**A step, and a sequence.** At depth `i`, conditioned on everything emitted
before it, the history is `x + d_1..d_{i-1}`. Both `q_i` (the drafter's
distribution given that history) and `p_i` (verification row `i - 1`) are
conditioned on exactly that history. Row `i - 1` depends only on tokens up to
its own position, because attention is causal, so drafts after it cannot
change it. The one-position argument therefore applies at every depth: the
token emitted there is distributed as `p_i`. A rejection ends the step, and
the later drafts are discarded unseen. They lie after the emitted token, so
dropping them biases nothing. If every draft is accepted, the bonus token is
a plain draw from `p_{k+1}`. Each emitted token is distributed as the
target's next-token distribution given everything before it. By induction,
the whole sequence has the target's autoregressive distribution (Leviathan
et al. 2023, Theorem 1). Nothing about `q` matters except that `d` really
was drawn from it, so a bad drafter costs speed, never quality.

**What the argument needs, and what enforces it:**

| The argument assumes | How the code keeps it | Test |
| --- | --- | --- |
| `p` is exactly the distribution plain sampling draws from | `Sampler::distribution` reuses `sample()`'s stages (repetition penalty, temperature, top-k, top-p, softmax) line for line. Where `sample()` returns without drawing (greedy, all `-inf`/NaN, a `+inf` logit), `distribution()` is one-hot at that id | `tests/sampling`; "sample() draws from distribution()" |
| Row `i` is scored with history `x + d_1..d_i` | the decoder appends each accepted draft to the context before testing the next | greedy and sampled cases with repetition penalties |
| `q` is what `d` was drawn from | `DraftModel` writes `q_i = distribution(...)` of its logits and draws `d_i = sample_from(q_i)`. A deterministic drafter reports one-hot (empty `probs`) | "DraftModel: each probs row is distribution() of the draft's logits" |
| `u` is independent of `d` | the draft's RNG is seeded with `splitmix64(seed)`, never with the decoder's seed | "draft and decoder made from one set of params" |
| the residual is a distribution | if rounding leaves it no mass (`p` and `q` equal to float precision), the replacement is drawn from `p` | "with no residual mass the replacement is drawn from p" |

The independence row was found by review, not by design. The CLI hands the
draft and the decoder the same `SamplingParams`. Two `mt19937_64` streams
seeded alike would make the first draft's index and the `u` that tests it
the same engine output. On the tiny test model, that gave first-draft
acceptance 0.531 against `1 - TV(p, q) = 0.489`, and a chi-square of 15,509
against a critical value of 492 (as reported by the review; the broken build
is not committed). With `splitmix64(seed)` the committed test gives
chi-square 293.6 against 491.8, and first-draft acceptance 9,813 of 20,000
(0.491).

Two consequences for users:

* The same seed does **not** give the same ids as a plain run. The RNG is
  consumed differently: one uniform per tested draft token, and one draw per
  replacement or bonus. Only the distribution is the same, and the tests
  check the distribution.
* Greedy is the degenerate case. `p` is one-hot at the argmax, so a draft
  token is accepted iff it is the argmax, and the replacement or bonus is the
  argmax. The decoder short-circuits this case and uses no RNG.

### 2.3 Greedy equality, and a measured caveat

The greedy guarantee is: "every id is the argmax of the target's logits for
its position *as forward_all computes them*". Whether that equals plain
greedy decoding (one-token `forward()` passes) id for id depends on whether
the verification pass reproduces the decode pass's logits bit for bit. It
does not. `ops::matmul` reassociates differently at different row counts,
which the `ops.h` contract allows. The committed test ("SmolLM2: forward_all
rows match one-token passes, for every weight format") measures it on oracle
prompt p2, verifying `k` of torch's greedy ids. Max abs logit difference
between `forward_all` rows and one-token passes, release build:

| weights | k = 1 | k = 8 | k = 31 | rows bitwise equal |
| --- | ---: | ---: | ---: | --- |
| F32 | 1.5e-5 | 3.1e-5 | 4.6e-5 | none |
| BF16 | 1.7e-5 | 3.8e-5 | 7.7e-5 | none |
| Q8_0 | 4.1e-5 | 5.9e-5 | 7.0e-5 | none |

That is at most 19% of `tol::kLogits`, and every row has the same argmax as
plain decoding. An earlier measurement during design, on another context
(not committed), saw up to 9.0e-5 with BF16 weights, and bitwise-equal Q8_0
rows for k ≤ 4. The plain engine already reproduces torch's 64 greedy ids
despite larger differences from torch. A flip therefore needs the top two
logits within about 1e-4 of each other. Consequences:

* The greedy tests compare speculative ids with plain greedy ids **and** with
  the oracle's `p*_greedy_ids.npy`, exactly. On a failure the test prints the
  target's top-2 logit margin at the first divergence, so that a genuine
  near-tie can be told apart from a bug. No divergence has occurred, in the
  tests or in any benchmark run.
* The README says "plain greedy decoding's ids, except at near-ties", never
  "bit-identical".
* A batch-invariant kernel mode would make greedy equality exact by
  construction. That is a kernel project of its own.

### 2.4 Drafters

**DraftModel** (`Model&` plus its own `SamplingParams` and RNG). Its KV cache
is its state. `propose(context, k)`:

1. `lcp` = the longest common prefix of the ids its cache holds and
   `context`, capped at `context.size() - 1`. This rewinds rejected drafts. It
   needs no accept/reject callback from the decoder, because the context alone
   says what survived.
2. Feed `context[lcp, N)` in one `forward()`. That is the prompt on the first
   call, and usually one or two tokens after it (two after a fully accepted
   step, since `d_k` was never fed).
3. For `i = 1..k`: `q_i = distribution(logits, context + d_<i)` and
   `d_i = sample_from(q_i)` (the argmax under greedy, with empty `probs`).
   Then one single-token `forward()`, unless `i == k`.

That is `k` draft passes per step, reported in `DraftProposal::forward_passes`.
The draft must hold `context.size() + k - 1` positions; near the end of its
cache it proposes fewer. The CLI builds it from a Q8_0 copy of the loaded
weights (`quantize_weights_q8_0`), 143 MB for SmolLM2-135M.

**NgramDraft(max_ngram = 3, min_ngram = 1)** (prompt lookup; Saxena 2023,
and the n-gram drafter of vLLM and transformers). For `n` from `max_ngram`
down to `min_ngram`, it finds the most recent earlier occurrence of the
context's last `n` tokens and proposes up to `k` tokens that followed it.
It is deterministic, so `probs` stays empty (one-hot), there is no RNG, and
it runs no forward pass. A backward scan costs O(N·n) per step, negligible
next to a pass. Under sampling, a one-hot draft `d` is accepted with
probability `p(d)`.

### 2.5 What speedup to expect, and what was measured

With per-token acceptance probability `α` and `k` drafts, the expected tokens
per step are `(1 - α^(k+1)) / (1 - α)`. The textbook cost of a step is one
verification pass plus `k` draft passes at relative cost `c`. The
verification pass is taken as one decode pass, because decode is bound by
reading the weights and a pass over `k + 1` tokens reads them once:

```
speedup ≈ (1 - α^(k+1)) / ((1 - α) · (1 + k·c))
```

On this CPU, at this model size, the "one decode pass" assumption fails.
`minillm_bench_spec` measures the verification cost `v(m)` of an `m`-token
pass and the draft cost `c`, both in target decode passes (§5.4).
Verification of `m = 9` tokens costs 1.84–2.06 passes with F32 weights and
3.62 with BF16. The same-size Q8_0 draft costs `c` = 0.42–0.48 of an F32 pass
and 0.91 of a BF16 one. The bench therefore predicts with the measured costs
instead:

```
predicted speedup = tokens per step / (v(mean m) + draft passes per step · c)
```

It writes this as `spec.predicted_speedup` next to the measured decode-only
speedup. Two examples at k = 4, greedy, F32: the Q8_0 draft on prose predicts
1.47x where 1.40x was measured, and n-gram on code 1.56x where 1.59x was
measured. Over all 48 cells per drafter the prediction is off by -0.05x to
+0.34x for the Q8_0 draft (it mostly runs high), and by -0.21x to +0.28x for
n-gram. Two lessons:

* **Q8_0 self-draft:** `α` is high, since Q8_0's KL from fp32 is about 1e-2,
  but `c` is the Q8_0/F32 cost ratio, not the ~1/3 of a draft a third the
  size. Against a BF16 target `c` is almost 1, and no acceptance rate can
  pay for it. A same-size quantized draft is the worst case for speculative
  decoding. A 135M draft for a 360M or 1.7B target is the natural next
  experiment.
* **N-gram:** `c = 0`, so any accepted token is profit, provided the
  verification pass is cheap. It is large on text that copies its context
  and near 1x elsewhere. Under sampling, deterministic drafts are rarely
  accepted on free text, and the extra verification rows cost more than they
  save (§5.3).

### 2.6 Stats

`SpeculativeStats` holds:

* steps, target passes (prefills included) and draft passes
* tokens generated, drafts proposed and drafts accepted
* `accepted_per_step[j]`: a histogram over `j = 0..k`
* `tested_at[i]` / `accepted_at[i]`: acceptance by depth. Draft `i` is only
  tested when all earlier ones were accepted.

The derived values are `acceptance_rate() = accepted / proposed` and
`tokens_per_step() = generated / steps`.

`acceptance_rate()` counts drafts after the first rejection as proposed and
not accepted. It is therefore lower than the per-token `α` of §2.5, which
`accepted_at[i] / tested_at[i]` estimates. Tokens per target pass is the
direct measure of what a step yields. The CLI prints acceptance, tokens per
verification pass, target passes and draft passes after the timing line.

---

## 3. Paged KV cache

### 3.1 Layout

```
K pool, V pool: [n_layers, n_blocks, block_size, n_kv_heads, head_dim]  F32
position p of a sequence  ->  block block_table[p / block_size], slot p % block_size
```

```mermaid
flowchart LR
  subgraph pool["K and V pools: a block id names block_size positions in every layer"]
    b4["block 4<br/>positions 0-15<br/>refcount 2"]
    b9["block 9<br/>positions 16-31<br/>refcount 2"]
    b2["block 2<br/>A's positions 32-36<br/>refcount 1"]
    b7["block 7<br/>B's positions 32-41<br/>refcount 1"]
  end
  subgraph seqA["sequence A: 37 tokens, block_size 16"]
    a0["table entry 0"]
    a1["table entry 1"]
    a2["table entry 2"]
  end
  subgraph seqB["sequence B = fork of A, then 5 tokens appended"]
    c0["table entry 0"]
    c1["table entry 1"]
    c2["table entry 2"]
  end
  a0 --> b4
  a1 --> b9
  a2 --> b2
  c0 --> b4
  c1 --> b9
  c2 --> b7
  b2 -.->|"copy on write of slots 0-4, at the first append to B"| b7
```

`fork(A)` gives B A's three blocks, each with one more reference, and copies
nothing. B's first append would write into block 2, which is shared, so
`append()` first copies it to a fresh block 7 and points B's last table entry
there. Only slots `[0, 37 % 16)`, that is 0–4, carry data into the copy. The
two full blocks stay shared for both sequences' lifetimes.

Block `b` of layer `l` is one contiguous `[block_size, n_kv_heads, head_dim]`
run, the same layout as `block_size` positions of a `KVCache` layer. One
block id covers all layers. The pool is allocated at construction and never
resized, as vLLM preallocates GPU memory. It is allocated with `new float[]`,
which leaves it uninitialized, not with `Tensor::empty`, which zero-fills and
so would make every page resident at once. Pages become resident as blocks
are first written. The FIFO free list (§3.2) hands out every block in turn
under churn, though, so a long-running cache ends up holding its whole pool.
What paging saves is the size of the pool a workload needs: the blocks in
use at its peak, which is what the bench reports.

### 3.2 Allocator

`BlockAllocator` holds refcounts plus a FIFO free list: an intrusive doubly
linked list, with every operation O(1). FIFO matters for prefix caching. A
released block keeps its cached contents until it is handed out again, so
the queue order is the eviction order, least recently released first.
`acquire(id)` takes a particular free block out of the middle of the queue.
That is how a prefix-cache hit revives a released block.

### 3.3 Invariants (paged_kv_cache.h states them)

1. `block_table(seq).size() == ceil(length / block_size)`.
2. refcount(b) = the number of table entries naming `b`; `b` is free iff it
   is 0.
3. A block is written only with refcount 1 and not in the prefix cache. If
   either fails, `append()` first copies the block holding `start`. The copy
   carries slots `[0, start % block_size)` of every layer.
4. A cached block is full, holds exactly the K/V of the token prefix it is
   indexed under, and is never written again.
5. Positions `[0, length)` are `tokens(seq)`, once written.

The test suite checks all five after every step of a random operation
sequence, against a naive model (§4.2).

### 3.4 Write protocol, rollback and failure

```
cache.append(seq, start, tokens)   // truncate to start, CoW, allocate; length = start + n
k_slot / v_slot(seq, layer, pos)   // the pass writes every new position
cache.commit(seq)                  // full blocks enter the prefix cache
```

`truncate(seq, len)` is the rollback. Blocks past the new end lose a
reference. A block that becomes partial stays shared or cached, and the next
append copies it (invariant 3). A cached block is therefore immutable forever,
without truncate having to unregister anything. `k_slot` throws
`std::logic_error` if invariant 3 would break. A missing CoW is then a test
failure, never a silent corruption of another sequence.

`append()` is all or nothing. It checks the pool before changing anything,
and `blocks_needed()` lets a scheduler ask first. If the pass itself throws
partway (from the hidden-state hook, say), the paged overload truncates the
sequence back to `start_pos` and commits nothing. No half-written position
survives, and none can enter the prefix cache. The model's own cache follows
the same rule: a rewinding pass that throws leaves `seq_len() == start_pos`.

### 3.5 Prefix caching (vLLM's automatic prefix caching)

**Indexing.** At `commit`, each full block not yet cached is indexed under
`key = hash(parent block's key, the block's block_size tokens)`. The hash is
a SplitMix64-style mixer. Each cached block records its tokens, its parent's
id, and the parent's *generation* at that moment.

**Lookup.** `create_with_prefix(tokens)` walks the prompt a block at a time
from position 0:

```mermaid
flowchart TD
  start["create_with_prefix(tokens)"] --> more{"another full block<br/>of tokens left?"}
  more -->|no| stop["the new sequence starts with the m positions matched,<br/>m capped at tokens.size() - 1"]
  more -->|yes| look{"a cached block under<br/>key = hash(parent key, block tokens)?"}
  look -->|no| stop
  look -->|yes| check{"same tokens, and cached as the child<br/>of the block matched one step before,<br/>in that block's current generation?"}
  check -->|no| stop
  check -->|yes| take["retain it if in use, acquire it if free:<br/>nothing copied, nothing computed"]
  take --> more
```

The hash only finds candidates, and tokens are always compared, so a
collision costs a comparison, never a wrong match. By induction, the matched
blocks hold the keys and values of exactly the prompt's prefix, computed by
the very passes that computed them for the sequence that cached them. A hit
therefore changes no bit of any later logit. `m` is capped at
`tokens.size() - 1`, so the pass that yields the next token's logits always
runs. vLLM does the same.

**Eviction.** `allocate()` takes the block that has been free longest. If
that block is cached, it leaves the index and its generation goes up. Its
cached children then stop matching, because they were registered under the
old generation: they stay in the index, unreachable, until they are evicted
in turn. Sequences release their blocks last block first, so the deepest
blocks of a sequence are evicted first, and the shared beginnings of prompts
last.

**Duplicates are kept.** A capped hit on a block-aligned prompt copies the
last matched block before its final slot is recomputed. `commit` then caches
the copy under the same key, parent and tokens as the original (as do two
requests that compute one prompt at once). The copy works like vLLM's blocks
of equal hash:

* It costs no capacity, because cached blocks are free blocks.
* A lookup takes the oldest of the two, and the copy serves once that one is
  evicted.
* It is not merged with the original. Its last slot came from another pass,
  so the bits may differ, and children computed over one must not hang off
  the other.

### 3.6 The model's paged pass

`Model::forward(PagedKVCache&, SeqId, tokens, start_pos)` runs the same
layer loop as `forward()`. The header commit factored the loop out as
`Model::Impl::run()` (`src/model/model_impl.h`), which reaches keys and
values only through a `model_detail::KvBackend`:

```mermaid
flowchart LR
  own["Model::forward / forward_all<br/>on the model's own KVCache"] --> run
  paged["Model::forward / forward_all<br/>on a PagedKVCache sequence"] --> run
  run["Model::Impl::run<br/>the one layer loop"] -->|new_rows, attend| backend{{"KvBackend"}}
  backend --> oc["OwnCache<br/>k_proj, v_proj write the cache in place<br/>ops::attention on contiguous views"]
  backend --> pc["PagedCache<br/>staged rows copied into k_slot, v_slot<br/>paged_attention over the block table"]
  oc --> kernel["attention_kernel.h<br/>one online-softmax kernel,<br/>keys read through a key source"]
  pc --> kernel
```

```
new_rows(layer, stage_k, stage_v) -> (k, v)   where k_proj / v_proj write [n, kv_dim]
attend(layer, q, scale, out)                  attention over [0, start_pos + n)
```

The two backends differ as follows:

* **The model's own cache** returns views of its slots. Keys and values are
  projected in place, as before, and nothing is staged.
* **The paged backend** returns the arena's staging tensors. In `attend()` it
  copies them into `k_slot`/`v_slot`, then calls `paged_attention`.

The layer loop therefore exists once.

`paged_attention` is `ops::attention`'s kernel with a different key source.
The kernel visits keys in blocks of `kKeyBlock = 128` with a running max and
sum (the flash-attention recurrence). A contiguous view hands it one run of
keys per 128-key block. A paged sequence (`PagedKeys`, `paged_keys.h`) hands
it one run per stretch of the 128-key block that lies in cache blocks
consecutive in the pool, read in place. In the pool's
`[n_layers, n_blocks, block_size, n_kv_heads, head_dim]` layout, slot 0 of
block `b + 1` directly follows the last slot of block `b`, so where
`table[i + 1] == table[i] + 1` the keys form one strided run. A new run, which
reloads the tile's query or output slices, starts only where the table jumps.
A fresh pool hands out ascending ids, so a sequence that grew alone costs one
run per 128 keys, as a contiguous view does. `erase()` and `truncate()`
release blocks last first, though, so a sequence that reuses a whole erased
table gets it in descending order, and runs break at every block again. The
128-key blocks are the same either way, and every score and output element
is accumulated over the same keys in the same order. So the source changes
only the addresses that values are loaded from, and where the runs break.
`paged_attention` computes **bit
for bit** what `ops::attention` computes on `gather()`'s contiguous copy, at
any thread count, and a paged pass returns bit for bit the logits of the
same pass on the model's own cache. The header promises only
`tol::kAttention`; the tests hold the implementation to the stronger,
bit-for-bit result. The staging copy costs `2 · n · kv_dim` floats per
layer, against the projections' `n · kv_dim · hidden` multiply-adds each.

Two later kernel changes keep that equality, because neither depends on the
key source. Adjacent prefill or verification rows go through the keys in
pairs, sharing each K/V load, and a row of 512 keys or more is computed in
splits of 256 keys whose partials are folded in order (split-K), spread over
the threads when a pass has fewer (row pair, KV head) units than threads.
Where the splits fall depends only on the row's key count, and every score
and output element is summed in an order fixed by the row alone, and
rounded the same way: no sum is left as a loop the compiler can vectorize as
a reduction. (One was: the outputs past the last whole 4-float vector of
`head_dim`. With one KV head of `head_dim` 1, release Clang on arm64 fused
some of its multiply-adds and not others depending on the length of the run,
so pairing and paging changed a few ulps there until review found it.) So a
row is the same bits paired or not, split on one thread or many, and paged
or contiguous; the split-row cases of §4.2 check it through the paged cache.
The model's own cache may also store K/V as BF16 (opt-in, `--kv-cache
bf16`); the paged cache stays F32.

A paged sequence may grow to `max_position_embeddings`. The model's
`max_seq_len` bounds only one pass's tokens (the arena). The Model still
allocates its own contiguous cache for `max_seq_len` positions, so a
paged-only user should construct it with a small `max_seq_len`.

### 3.7 Memory and fragmentation stats

`PagedKVCacheStats` reports:

* used, free, cached and shared blocks
* `logical_tokens` (Σ length), `slots_used` (distinct valid slots) and
  `slots_allocated`
* bytes per block, for the pool, and in use
* CoW copies and prefix-hit tokens

Two figures are derived from these:

* internal fragmentation = `1 - slots_used / slots_allocated`. Only last
  blocks are partial, so it stays below `block_size / tokens per sequence`.
* sharing factor = `logical_tokens / slots_used`. Above 1, sharing saves
  memory.

For B sequences sharing a P-token prompt with G generated tokens each, the
bench compares:

| scheme | KV positions stored |
| --- | --- |
| contiguous, preallocated (`KVCache`, `max_seq_len` each) | `B · max_seq_len` |
| contiguous, exact length | `B · (P + G)` |
| paged, no sharing | `B · ceil((P + G) / bs) · bs` |
| paged, fork / prefix cache | `ceil(P / bs) · bs + B · (≈ G + CoW tail)` |

---

## 4. Tests: what each suite proves

All tests are deterministic. Their seeds are fixed, except for the prompts of
the greedy repetition-penalty case, which it searches for from fixed seeds:
libc++ and libstdc++ draw different inputs from one seed
(`tests/common/random.h`), and fixed prompts held the case's premise on one
only. The search finds the same seeds on every run on a given platform. Every
statistical check in `tests/speculative` is Pearson's chi-square (or a
binomial bound) at a false-failure probability of 1e-6 for a correct
implementation. Each check also shows it has power: the same counts fail
against the wrong distribution (the draft's own `q` instead of `p`).

Under TSan, `test_speculative` skips eight cases (`doctest::skip(kTsan)`): the
end-to-end sampling cases on the tiny model, the nine configurations of §4.1
and the 1 - TV case. Every kernel call in them runs inline on the calling
thread, so TSan has no race in them to find, and they are most of its time: on
an M-series Mac, 240 s of the 268 that the cases needing no checkpoint take.
Under ASan the Linux runner takes 4 times as long as a Mac over those cases,
which would put its TSan run past ctest's 600 s limit. Three new cases skip
TSan the same way, as cases on main already do: `test_cli`'s
`--kv-cache bf16` and `--draft` end-to-end runs and `test_model`'s BF16 KV
budget. No test adds any other skip. The SmolLM2 cases use the existing
`MINILLM_SKIP_WITHOUT_ORACLE` paths, which CI provides, so `ci/run.sh`'s
no-skip rule still holds: it counts only the skips those paths report.

Status on this branch (release build, all with the checkpoint and oracle):

| Suite | Cases | Assertions | Time |
| --- | ---: | ---: | ---: |
| `test_speculative` | 27 | 254,598 | 12 s |
| `test_paged_kv` | 36 | 74,975 | 5.5 s |
| `test_sampling` | 32 | 64,517 | 0.6 s |

All three suites passed with no skips. The same suites, plus `test_attention`,
also pass under ASan + UBSan. Under ASan the SmolLM2 cases run a reduced
matrix: one prompt per drafter, k ∈ {1, 4}, 16 tokens. `test_model` ran only
its tiny-model cases under ASan, to keep each run short. TSan and GCC 13
have not yet run on these changes; CI will be the first to run them.

### 4.1 tests/speculative (with tests/sampling and tests/model)

| Test | What it proves |
| --- | --- |
| `distribution` cases (tests/sampling, tests/speculative) | `distribution()` is one-hot exactly where `sample()` takes no draw. It keeps exactly the ids `sample()` may return, with softmax weights. `sample()`'s frequencies pass chi-square against it for every stage combination. `uniform()` and `sample_from()` are pinned to `mt19937_64` outputs |
| `verify_draft_token: the marginal ... is p` | The exact marginal `min(p, q) + P(reject) · residual` equals `p`, in arithmetic with no sampling, using the residual the function itself writes, for `q` close to, far from and disjoint from `p`, and for one-hot `q` |
| `verify_draft_token: fixed-seed draws ...` | Draws pass chi-square against `p`, and are accepted at `1 - TV(p, q)` |
| `NgramDraft proposes ...` | The documented continuation: longest n first, most recent occurrence, cut at the end of the context |
| `DraftModel: ...` (3 cases) | Proposals survive arbitrary rewinds. Each `probs` row is `distribution()` of the draft's logits, and `d_i` is its draw. The drafter proposes fewer at the end of its cache |
| `greedy on the tiny model ...` | The decoder's ids equal plain greedy's for every drafter and k |
| `greedy with a repetition penalty ...` | Each row is verified with the history that holds the drafts before it (penalties 1.3 and 2) |
| `sampling: ...` (9 configurations) | End to end: tens of thousands of fixed-seed speculative generations on a tiny model with an 8-token vocabulary, against the **enumerated exact distribution** of 3-token continuations of plain sampling (4-token at k = 3) |
| `sampling: the first draft is accepted at exactly 1 - TV(p, q)` | Acceptance matches theory for a sampling draft, a greedy draft (at `p(d)`) and an n-gram draft |
| stopping, stats, argument checks | eos inside an accepted run; exactly `max_tokens`; `Σ histogram = steps`; the target's cache length after each step; every drafter contract violation rejected |
| `SmolLM2: greedy with a Q8_0 draft / n-gram drafts ...` | On all 3 oracle prompts, k ∈ {1, 2, 4, 8}, 32 tokens: ids equal to plain greedy **and** to torch's greedy ids. With the Q8_0 draft on p2, drafts were rejected (acceptance 0.94 / 1.00 / 0.86 / 0.82 at k = 1 / 2 / 4 / 8) and the ids still matched |
| `SmolLM2: always-right and always-wrong drafters ...` | A scripted drafter that is always right is fully accepted, 4 steps for 32 tokens at k = 8. One that is always wrong is never accepted, 32 steps. Both give torch's ids |
| `SmolLM2: forward_all rows match one-token passes ...` | Within `tol::kLogits` with the same argmax, for F32, BF16 and Q8_0 at k = 1, 8, 31 (the §2.3 table) |

The end-to-end sampling checks, as the release run on this branch printed
them (critical values at 1e-6):

| Configuration (target params; draft) | k | Runs | chi-square (df) | Critical | Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| T = 1; draft model with other weights | 2 | 20,000 | 319.9 (351) | 491.8 | 0.40 |
| T = 0.8, top-k 5, top-p 0.9; unfiltered draft at T = 1.3 | 2 | 20,000 | 101.1 (81) | 156.8 | 0.27 |
| T = 1, repetition penalty 2; draft with other weights | 2 | 20,000 | 306.2 (341) | 480.0 | 0.46 |
| T = 0.9, penalty 1.3; draft with other weights | 2 | 20,000 | 352.0 (395) | 543.4 | 0.57 |
| T = 1, 4-token sequences; draft with other weights | 3 | 40,000 | 1088.8 (1091) | 1327.7 | 0.34 |
| T = 1, penalty 1.3; n-gram | 2 | 20,000 | 404.9 (393) | 541.1 | 0.10 |
| T = 1.2, top-p 0.8; greedy draft model | 1 | 20,000 | 59.7 (87) | 164.9 | 0.21 |
| T = 0.7; draft with the target's own weights | 2 | 20,000 | 227.3 (198) | 307.6 | 1.00 |
| T = 1; draft and decoder built from one set of params, as the CLI does | 4 | 20,000 | 293.6 (351) | 491.8 | first draft 0.491 vs 1 - TV = 0.489 |

In the k = 3 case the third draft was tested 9,733 times and accepted 5,248
times. Review found two test gaps here: no test drafted more than two tokens
per sampled step, and no test checked which history a row was verified with.
It closed both and checked them with deliberately broken builds (not
committed). As reported by the review, a build that verified with a stale
penalty history failed at chi-square 1682 and 1290 against a critical value
of 480. A build that read the wrong `q` row failed at 1591 against 1328.

### 4.2 tests/paged_kv

| Test | What it proves |
| --- | --- |
| `BlockAllocator: ...` (6 cases) | FIFO order, refcounts, `acquire()` from the middle of the free list, every misuse (double free included), and a long random run against a naive refcount array plus `std::deque` |
| `random runs keep all five invariants ...` | Fixed-seed runs of 1,500 operations (create / create_with_prefix / fork / append / truncate / commit / erase) at block sizes 1, 3, 4, 7, 16, with and without prefix caching. All five §3.3 invariants are checked after **every** operation against a naive model in which a sequence is its token list. Every fake key/value is a function of its token prefix, so whatever path a position took (computed, forked or matched), what `gather()` must read back is known. Every run reaches failed appends, and also CoW copies (block size > 1) and prefix hits (with caching) |
| `random runs: a hash under which every block collides changes nothing` | With every block hash colliding, the run's trace is identical to the real hash's: matching never relies on the hash |
| CoW and fork cases | A write after `fork()` never reaches the other sequence; the shared last block is copied once, by the first writer only; a fork at a block boundary copies nothing |
| prefix-caching cases | A hit reuses the very blocks, matched token for token; at least one token is always left to compute; released blocks are revived until evicted, oldest first; a duplicate serves once the original is evicted |
| `paged_attention is ops::attention on gather()'s copy, bit for bit` | Bit for bit against `ops::attention`, within `tol::kAttention` of `ref::attention`, thread-invariant. Block sizes do and do not divide the length, and the block tables are **shuffled**, because a fresh cache's FIFO would make every table the identity. A kernel that ignores the table fails 250 assertions (as reported by the review) |
| `PagedKeys: ...` (2 cases) | The key source hands the kernel one run per stretch of blocks consecutive in the pool, and no longer: hand-checked runs over contiguous, partly contiguous, descending and gapped tables, and every key range of five table layouts (contiguous, contiguous from block 3, partly contiguous, descending, strided) at block sizes 1, 3, 4 and 7 against the runs worked out key by key. The result is bit-exact whether or not runs merge, so only these cases see a lost merge |
| `paged_attention over contiguous, partly and non-contiguous tables` | The same bit-for-bit, thread-invariant and `ref::attention` checks over the five layouts, 300 keys, block sizes 1, 5 and 16. Merging across a one-block gap (a deliberately broken build, not committed) fails it, and every case above |
| `paged_attention splits long rows as ops::attention does, at any thread count` | At 2048 keys, where rows are computed in splits of 256 keys (split-K) and, with fewer (row pair, KV head) units than threads, the splits are spread over the threads: paged and contiguous are each thread-invariant and bit for bit equal, at block sizes 16 and 130 (which does not divide a split), over shuffled tables, for SmolLM2's heads and for one KV head of `head_dim` 1 |
| `tiny model: ...` (9 cases) | Paged passes give the own cache's logits and hidden states bit for bit, at block sizes 1, 7 and 16, for prefill, decode and rewinds, over the five table layouts at block sizes 1, 3 and 7, and past a 600-token prompt, where every row is split, at 1, 4 and 10 threads (the logits also thread-invariant). Two forks diverging after a shared prompt each equal their own unshared run, and a prefix hit changes no bit. A sequence may outgrow `max_seq_len`. A pass that throws midway leaves the sequence at `start_pos` with nothing cached. Every argument is checked before anything is written |
| `SmolLM2: greedy through the paged cache ...` | The oracle's 64 greedy ids through the paged cache at block size 16 on all 3 prompts (and 16 ids at block sizes 7 and 1 on one prompt), with logits bitwise equal to the own cache's at every step |
| `SmolLM2: two forks ..., and a prefix-cache hit, change no bit` | Two forks diverge after a shared prompt (one CoW copy) and stay bitwise equal to their own-cache runs. A later request hits the cached block and gets bitwise the same logits |
| stats cases | Fragmentation and sharing on hand-computed cases, recomputed from the block tables after every random step |

### 4.3 What review changed

After the implementation, an adversarial review raised 14 findings. 10 were
real and are fixed:

| Finding | Fix | Commit |
| --- | --- | --- |
| Draft and decoder RNGs seeded alike (§2.2) | `DraftModel` seeds with `splitmix64(seed)` | `5aa0e5c` |
| No test catches a wrong penalty history | greedy and sampled penalty cases | `4f774b6` |
| No sampled test drafts more than 2 per step | the k = 3, 4-token case | `fbb79ad` |
| `speculative.h` overstated greedy equality | near-tie caveat in the header | `2afd7c1` |
| A paged pass that throws left half-written positions | truncate to `start_pos`, commit nothing; the same for the own cache | `8c008ea`, `f8b7ca0` |
| Pool zero-filled although documented as lazy | `new float[]`; `minillm_bench_paged --memory-only` now peaks at 29 MB RSS (measured on this branch; 1.89 GB before, as reported by the review) | `b0aeb59` |
| `blocks_needed` signed overflow near `INT64_MAX` | throws `std::invalid_argument` | `841a64c` |
| Fork scenario's prompt was block-aligned | a 250-token scenario | `d525d23` |
| Fragmentation lengths depended on the standard library | drawn from raw `mt19937_64` output | `474160a` |
| `paged_attention` test only saw identity block tables | shuffled free list | `d83ef33` |

The remaining four needed no fix:

* The paged decode-speed claim was reworded to name the context it was
  measured at (`3a9a450`).
* Duplicate cached blocks were kept on purpose (§3.5, `163184c`).
* The decoder's rule and the paged cache were reviewed and found correct.

---

## 5. Benchmarks

### 5.1 Method

| | |
| --- | --- |
| Machine | Apple M4 (4 performance + 6 efficiency cores), 16 GB |
| Build | Apple clang 21, Release (`-O3 -DNDEBUG`), warnings as errors |
| Model | SmolLM2-135M; F32 target unless marked BF16; the draft is a Q8_0 copy of the same checkpoint |
| Threads | `--threads 2` everywhere |
| Load | shared machine, load average 3.5–5.8 during the runs, every run under `nice -n 19`, each under 80 s |
| Prompts | **prose**: 40 tokens of free text; **code**: 62 tokens of Python that repeats its own structure; **json**: 92 tokens of JSON records that repeat their keys. Each run generates 64 tokens |

How the numbers are aggregated:

* **Greedy runs** do the same work in every round. Each time is the fastest
  of 3 interleaved rounds (the least disturbed), and speedups are ratios of
  those times. Every greedy speculative run produced the same ids as plain
  greedy decoding; the binary checks.
* **Sampled runs** (temperature 0.8, no top-k/top-p) draw a different sample
  in each of 5 rounds, with seeds 43–47 shared by all contenders in a round.
  Times are medians, speedups are ratios of medians, and acceptance is
  pooled over the rounds.
* **End-to-end** speedup compares whole `generate()` calls, prompt passes
  included. **Decode-only** subtracts the prompt passes, which are timed
  separately in the same round.
* **Noise.** The temperature-0.8 prose run was repeated with the same seeds.
  Acceptance was identical, but median tok/s moved by up to 10%. Treat
  differences under about 10% as noise, and compare ratios within a run, not
  absolute tok/s across runs. The target's one-token decode pass, the same
  work in every run, measured 8.6–9.5 ms across the five F32 runs.

### 5.2 Speculative decoding: tokens/s at k = 4

k = 4 is the CLI's default `--num-draft`. F32 target, 2 threads.

| prompt | sampling | plain tok/s | Q8_0 draft tok/s | speedup | n-gram tok/s | speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 105.0 | 126.2 | 1.20x | 128.3 | 1.22x |
| code | greedy | 99.0 | 111.5 | 1.13x | 145.3 | 1.47x |
| json | greedy | 90.4 | 96.5 | 1.07x | 138.9 | 1.54x |
| prose | T=0.8 | 87.2 | 103.1 | 1.18x | 89.3 | 1.02x |
| code | T=0.8 | 72.3 | 87.5 | 1.21x | 86.0 | 1.19x |
| json | T=0.8 | 68.6 | 69.0 | 1.01x | 85.6 | 1.25x |

### 5.3 Acceptance and speedup against draft length k

F32 target, 2 threads. Acceptance is accepted / proposed (§2.6).

**Acceptance rate:**

| drafter | prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | prose | greedy | 0.94 | 0.98 | 0.96 | 0.91 | 0.90 | 0.81 |
| Q8_0 | code | greedy | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Q8_0 | json | greedy | 0.97 | 0.98 | 0.94 | 0.98 | 0.90 | 0.89 |
| Q8_0 | prose | T=0.8 | 0.98 | 0.94 | 0.96 | 0.92 | 0.94 | 0.89 |
| Q8_0 | code | T=0.8 | 0.99 | 1.00 | 0.98 | 1.00 | 0.97 | 0.98 |
| Q8_0 | json | T=0.8 | 0.98 | 0.97 | 0.98 | 0.97 | 0.95 | 0.92 |
| n-gram | prose | greedy | 0.59 | 0.40 | 0.37 | 0.29 | 0.25 | 0.19 |
| n-gram | code | greedy | 0.68 | 0.55 | 0.59 | 0.44 | 0.57 | 0.59 |
| n-gram | json | greedy | 0.76 | 0.74 | 0.59 | 0.53 | 0.36 | 0.35 |
| n-gram | prose | T=0.8 | 0.20 | 0.09 | 0.07 | 0.06 | 0.04 | 0.03 |
| n-gram | code | T=0.8 | 0.48 | 0.36 | 0.40 | 0.33 | 0.26 | 0.22 |
| n-gram | json | T=0.8 | 0.61 | 0.40 | 0.43 | 0.43 | 0.26 | 0.25 |

**Tokens per target pass** (plain decoding makes 1; with 64 tokens generated,
the last step is cut short, so all-accepted k = 8 shows 8.00, not 9):

| drafter | prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | prose | greedy | 1.94 | 2.91 | 3.76 | 4.57 | 6.40 | 7.11 |
| Q8_0 | code | greedy | 2.00 | 2.91 | 4.00 | 4.92 | 6.40 | 8.00 |
| Q8_0 | json | greedy | 1.94 | 2.91 | 3.76 | 4.92 | 6.40 | 8.00 |
| Q8_0 | prose | T=0.8 | 1.96 | 2.86 | 3.76 | 4.51 | 6.40 | 7.80 |
| Q8_0 | code | T=0.8 | 1.99 | 2.91 | 3.90 | 4.92 | 6.40 | 8.00 |
| Q8_0 | json | T=0.8 | 1.96 | 2.91 | 3.90 | 4.71 | 6.27 | 7.62 |
| n-gram | prose | greedy | 1.33 | 1.42 | 1.52 | 1.52 | 1.64 | 1.64 |
| n-gram | code | greedy | 1.56 | 1.88 | 2.21 | 2.13 | 2.67 | 3.37 |
| n-gram | json | greedy | 1.52 | 1.94 | 2.06 | 2.21 | 2.21 | 2.37 |
| n-gram | prose | T=0.8 | 1.08 | 1.08 | 1.08 | 1.09 | 1.09 | 1.09 |
| n-gram | code | T=0.8 | 1.33 | 1.43 | 1.78 | 1.77 | 1.98 | 2.08 |
| n-gram | json | T=0.8 | 1.33 | 1.34 | 1.59 | 1.68 | 1.56 | 1.68 |

**End-to-end speedup over plain decoding:**

| drafter | prompt | sampling | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | prose | greedy | 1.01x | 1.09x | 1.18x | 1.20x | 1.19x | 1.16x |
| Q8_0 | code | greedy | 0.97x | 1.00x | 1.11x | 1.13x | 1.11x | 1.18x |
| Q8_0 | json | greedy | 0.94x | 0.95x | 1.03x | 1.07x | 1.02x | 1.03x |
| Q8_0 | prose | T=0.8 | 1.05x | 1.14x | 1.25x | 1.18x | 1.16x | 1.20x |
| Q8_0 | code | T=0.8 | 0.79x | 1.05x | 1.14x | 1.21x | 1.14x | 1.17x |
| Q8_0 | json | T=0.8 | 0.89x | 1.00x | 1.00x | 1.01x | 1.00x | 1.01x |
| n-gram | prose | greedy | 1.18x | 1.15x | 1.25x | 1.22x | 1.17x | 1.16x |
| n-gram | code | greedy | 1.26x | 1.33x | 1.53x | 1.47x | 1.61x | 1.81x |
| n-gram | json | greedy | 1.27x | 1.39x | 1.46x | 1.54x | 1.33x | 1.40x |
| n-gram | prose | T=0.8 | 0.89x | 0.97x | 1.01x | 1.02x | 0.87x | 0.84x |
| n-gram | code | T=0.8 | 1.05x | 1.04x | 1.24x | 1.19x | 1.15x | 1.26x |
| n-gram | json | T=0.8 | 1.03x | 1.02x | 1.23x | 1.25x | 0.98x | 1.19x |

Decode-only speedups, which exclude the prompt passes, run higher:

* Q8_0: 0.90x–1.49x
* n-gram: up to 2.10x (code, greedy, k = 8)

The [results file](../bench/results/spec-paged-2026-12-06.md) has them in
full, with the best k per row.

The sampled Q8_0 rows above were measured before the seed fix of §2.2, so
the draft and the acceptance test shared one RNG stream. A rerun of the prose
cells after the fix, with the same seeds, measured acceptance 0.994 and 0.954
at k = 1 and 4, against 0.975 and 0.915 above. End-to-end speedup was 1.01x
and 1.22x, against 1.05x and 1.18x. Acceptance went up, not down, so the
rows were not inflated by the bug, and they stand.

What the tables say:

* **n-gram drafting is the useful drafter here.** It costs no forward passes
  and no memory. Greedy, it gives 1.47x–1.81x on code at k = 3–8 and
  1.33x–1.54x on JSON at k = 2–8. Even on prose it gives 1.15x–1.25x, where
  SmolLM2-135M's greedy continuation repeats itself.
* **Sampling hurts n-gram drafting on free text.** At T = 0.8 the target
  rarely picks the exact token a deterministic draft proposes. Prose
  acceptance falls to 3–20%, and k = 6 or 8 is slower than plain decoding
  (0.84x–0.87x): each step pays for a k + 1 token verification pass and
  keeps about one token. Code and JSON still gain, up to 1.26x and 1.25x.
* **The Q8_0 copy is almost always accepted (0.81–1.00), but too
  expensive.** It gives 1.00x–1.25x end to end at k = 3–8, and k = 1 is often
  slower than plain decoding.

### 5.4 Why the speedups are small: what a pass costs

Every run first times a verification pass over `m` tokens, `v(m)`, and one
Q8_0 draft pass, `c`. Both are in units of the target's one-token decode pass
at the code prompt's 62-token context:

| target | v(2) | v(3) | v(4) | v(5) | v(6) | v(7) | v(8) | v(9) | Q8_0 draft pass c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 | 1.26 | 1.37 | 1.37 | 1.44 | 1.58 | 1.76 | 1.68 | 1.84 | 0.42 |
| F32 (2nd run) | 1.17 | 1.40 | 1.38 | 1.44 | 1.53 | 1.92 | 1.82 | 2.01 | 0.48 |
| F32 (3rd run) | 1.17 | 1.34 | 1.36 | 1.40 | 1.50 | 1.91 | 1.77 | 2.06 | 0.48 |
| BF16 | 1.51 | 1.66 | 1.84 | 2.28 | 2.63 | 2.74 | 3.35 | 3.62 | 0.91 |

Speculative decoding assumes a pass over k + 1 tokens costs about one decode
pass. Here the weights are read once either way, but an m-row pass does m
times the multiply-adds. That is about 0.13 G per row for SmolLM2-135M, so
1.2 G for nine rows. At two threads, that is the same order of time as
reading the F32 weights once. (This is a back-of-envelope estimate from the
M4's FMA rate, not a profile.)

The BF16 kernel for fewer than 24 rows also widens each weight once per
group of four rows of x (`decode_rows` in `src/ops/bf16.cpp`), so its cost
grows faster with m. On a larger model, or a GPU where a decode pass leaves
the arithmetic units idle, `v(m)` stays much closer to 1.

### 5.5 BF16 target (the CLI default)

BF16 is what `--weights auto` picks for SmolLM2. Its decode pass is about
twice as fast as F32's. That makes a same-size Q8_0 draft almost as
expensive as the target, and verification relatively more expensive.
End-to-end speedup, greedy:

| prompt | plain tok/s | drafter | k=1 | k=2 | k=3 | k=4 | k=6 | k=8 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 197.8 | q8_0 | 0.65x | 0.68x | 0.65x | 0.53x | 0.52x | 0.47x |
| prose | 197.8 | ngram | 0.80x | 0.80x | 0.82x | 0.74x | 0.71x | 0.63x |
| code | 151.7 | q8_0 | 0.62x | 0.66x | 0.65x | 0.63x | 0.65x | 0.64x |
| code | 151.7 | ngram | 1.02x | 1.11x | 1.22x | 1.07x | 1.20x | 1.22x |

With a BF16 target the Q8_0 draft is always slower than plain decoding. Only
n-gram drafting on code still pays, up to 1.22x. The CLI's help text says so.

### 5.6 Memory of speculative decoding

Weights and KV caches are counted exactly as allocated, with KV sized for the
longest prompt + 64 tokens. Peak RSS comes from `getrusage`.

| run | target weights MiB | target KV MiB | Q8_0 draft weights MiB | draft KV MiB | peak RSS, target alone | peak RSS, with draft |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 target | 513.1 | 5.5 | 136.4 | 5.5 | 585.7 | 699.7 |
| BF16 target | 256.6 | 5.5 | 136.4 | 5.5 | 770.6 | 770.6 |

* **The Q8_0 draft** adds 136.4 MiB of weights and its own 5.5 MiB KV cache:
  +27% of an F32 target's bytes.
* **The BF16 row's "target alone" peak** is an artifact of the bench. It
  keeps the checkpoint's F32 tensors alive for the draft while it converts
  the target, so 770.6 MiB is the F32 and BF16 weights at once. This is
  documented but not fixed.
* **The n-gram drafter** adds no memory beyond the decoder's own buffers.
* **`forward_all`** grows the model's scratch arena by 32 logit rows
  (6.3 MB) plus two staging buffers. The effect on plain decoding's RSS was
  not measured.

### 5.7 Paged KV cache: memory

These are block accounting figures at SmolLM2's geometry: 30 layers × 3 KV
heads × 64 dims × K and V × 4 bytes = 45 KiB per position. They are the
cache's own counts after the same append, fork and commit calls a generation
makes. No model runs, so they do not depend on load, and they are exact. The
contiguous baseline is what this engine's `KVCache` allocates per sequence,
2048 positions; the bench checks its bytes per position against a real
`KVCache`. The paged rows count the blocks held once every sequence is at
full length. That is the peak, so it is the smallest pool that serves the
batch.

| scenario | contiguous, 2048 per sequence | contiguous, exact length | paged, no sharing (bs 8 / 16 / 32) | paged with sharing (bs 8 / 16 / 32) | sharing factor |
| --- | ---: | ---: | --- | --- | --- |
| 8 samples of one 256-token prompt, 128 tokens each | 720.0 | 135.0 | 135.0 / 135.0 / 135.0 | fork: 56.2 / 56.2 / 56.2 (0.42x)<br>prefix cache: 58.7 / 61.2 / 66.1 | 2.40<br>2.30 / 2.21 / 2.04 |
| the same with a 250-token prompt, off block boundaries | 720.0 | 132.9 | 135.0 / 135.0 / 135.0 | fork or prefix cache: 58.7 / 61.2 / 66.1 (0.44x–0.50x) | 2.35 / 2.25 / 2.08 |
| 16 requests: 512-token shared prompt + 32 own, 64 generated | 1440.0 | 427.5 | 427.5 / 427.5 / 427.5 | prefix cache: 90.0 at every bs (**0.21x**) | 4.75 |
| 32 requests: 300-token shared prompt, then 16–128 own, generating 16–512 (19,528 positions) | 2880.0 | 858.2 | 863.8 / 868.4 / 877.5 | prefix cache: 460.5 / 476.0 / 485.2 (0.54x–0.57x) | 1.89 / 1.84 / 1.84 |

All figures in MiB. Ratios are against the exact-length contiguous cache.
Three effects show up in these numbers:

* **Off a block boundary, fork pays for copy-on-write.** The first write of
  every sample but the last copies the shared, partly filled block (7
  copies), and that block is larger the larger the block size. Prefix
  caching ends at the same figures without copying: its hits stop at the
  last full block, and each request computes its own partial one.
* **Smaller blocks share more of a prompt** whose length is not a multiple
  of the block size. At block size 8, 296 of the 300 system-prompt tokens
  are shared; at 16 and 32, 288. Smaller blocks also waste less in each
  sequence's last block.
* **Contiguous caches sized for 2048 positions** hold 3.4x–5.4x the KV bytes
  the sequences need. With sharing, the paged pool needs 6–17% of them.

### 5.8 Internal fragmentation

32 sequences, lengths drawn uniformly from 64 to 1024 (17,548 positions;
lengths 104 to 999), no sharing:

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
sequence may be. Sized for the longest length actually drawn (999), it would
waste 45.11%. Paged waste grows roughly with `block_size / 2` per sequence,
as expected, since only last blocks are partial.

### 5.9 Paged decode speed and prefix-hit prefill

Greedy decode, 128-token prompt then 64 tokens, F32 weights, 2 threads, 7
interleaved rounds. The ratio is the median of per-round ratios (own-cache
time / paged time, so above 1 means faster than the own cache):

| cache | best tok/s | median per-round ratio vs own cache |
| --- | ---: | ---: |
| own contiguous KVCache | 95.2 | 1.000x |
| paged, block size 8 | 94.8 | 1.021x |
| paged, block size 16 | 95.0 | 1.012x |
| paged, block size 32 | 95.9 | 1.020x |

At 192 positions, paged decode is within 2% of the contiguous cache at every
block size, inside the noise. At that length attention is a small share of a
token's work. A shorter check at a 1024-token prompt (3 rounds, 32 decode
steps, text output only) measured median ratios of 0.958x (block size 16) and
0.963x (block size 8). That is inside the noise band too, but both are below
1. A few percent of overhead at long contexts is plausible and not ruled out.

These numbers predate the merging of runs across consecutive blocks (§3.6);
they were measured at one run per cache block. Each block size's pool is
reused across rounds, and `erase()` releases a sequence's blocks last first,
so the rounds alternate between ascending tables (which now merge into one
run per 128 keys) and descending ones (which still cannot merge). Not
re-measured yet.

Prefix-cache hits help time to first token, and more so for longer reused
prefixes:

| request | reused | cold prefill | with prefix hit | faster |
| --- | --- | ---: | ---: | ---: |
| 144 tokens | 128 positions, 16 computed | 219.8 ms | 27.3 ms | 8.32x (range 7.4x–8.5x over 7 rounds) |
| 1040 tokens | 1024 positions | 1545.8 ms | 33.9 ms | 45.6x |

### 5.10 Reproducing

From the repo root, with a Release build in `build/release`:

```sh
nice -n 19 ./build/release/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 3 --k 1,2,3,4,6,8 --prompts prose,code
nice -n 19 ./build/release/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 5 --k 1,2,3,4,6,8 --prompts code --temperature 0.8
nice -n 19 ./build/release/bench/minillm_bench_spec --threads 2 --tokens 64 --rounds 3 --k 1,2,3,4,6,8 --prompts prose,code --target bf16
nice -n 19 ./build/release/bench/minillm_bench_paged --threads 2 --rounds 7 --block-sizes 16,8,32
nice -n 19 ./build/release/bench/minillm_bench_paged --memory-only
```

The results file lists every invocation behind the tables, with its run
time (16–78 s each), and the command that builds the JSONL. Both binaries
print `minillm_bench`'s `BENCH {...}` line format and refuse to run from a
sanitizer or unoptimized build. `ci/run.sh` does not run them.

---

## 6. Limitations and next steps

* **Only one checkpoint.** SmolLM2-135M is the only model on this machine,
  so the draft model is a Q8_0 copy of the target. A same-size draft makes
  `c` large (§5.4), the worst case for speculative decoding. The next
  experiment is SmolLM2-135M drafting for SmolLM2-360M (a ~1.4 GB download)
  or 1.7B. `DraftModel` supports it unchanged.
* **CPU, small model, 2 threads.** Verification is not free here: `v(9)` is
  1.8–2.1 decode passes with F32 and 3.6 with BF16. The measured speedups
  are specific to this regime and say little about a GPU, where a decode
  pass is far more bandwidth-bound.
* **A shared machine.** Load average was 3.5–5.8. Differences under about 10%
  are noise, absolute tok/s are not comparable across runs, and only ratios
  measured in the same rounds are quoted. The 1024-context paged check is a
  single short run.
* **Small samples.** Three prompts of 40–92 tokens, 64 generated tokens, 3
  greedy or 5 sampled rounds. The "best k" of a row is a maximum over noisy
  cells and leans optimistic.
* **Greedy equality has a near-tie caveat** (§2.3). Exact equality would need
  batch-invariant kernels.
* **A fixed k.** The n-gram drafter loses on sampled prose at large k
  (0.84x). A drafter that shrinks k after rejections, or proposes only above
  some match length, would avoid that.
* **The paged cache is single-sequence per pass.** There is no batching, no
  scheduler, and no preemption or swapping. Speculative decoding runs on the
  model's own contiguous cache, not on the paged one; joining them is
  mechanical (`truncate` is already the rollback). The Model still allocates
  its own contiguous cache next to a paged one. Under churn, the FIFO free
  list eventually touches every block, so the whole pool becomes resident.
* **Not yet run:** TSan and GCC 13 on these changes (CI will be the first),
  and ASan on `test_model`'s SmolLM2 cases. The two benchmarks are run by
  hand, not in CI.

---

## 7. Code map

The public headers follow the repo's frozen-interface rule
(`docs/ARCHITECTURE.md` §1). They were written first, in the header commit
`266d8c4`. The implementations, tests and benchmarks were then built against
them, and the review of §4.3 came last.

| Path | What |
| --- | --- |
| `include/minillm/speculative.h` | the rejection rule, `DraftSource`, `DraftModel`, `NgramDraft`, `SpeculativeDecoder`, stats |
| `include/minillm/paged_kv_cache.h` | `BlockAllocator`, `PagedKVCache`, `PagedKVCacheStats`, `paged_attention` |
| `include/minillm/model.h` | `forward_all`, `kMaxForwardAllTokens`, the paged `forward` / `forward_all` |
| `include/minillm/sampler.h` | `distribution`, `sample_from`, `uniform` |
| `src/speculative/speculative_decoder.cpp` | the step of §2.1 and `verify_draft_token` |
| `src/speculative/draft_model.cpp`, `ngram_draft.cpp` | the drafters of §2.4 |
| `src/sampling/sampler.cpp` | `distribution()` on `sample()`'s own stages |
| `src/model/model_impl.h`, `model.cpp` | `Model::Impl::run()`, the `KvBackend` seam, `OwnCache`, `forward_all` |
| `src/model/paged_forward.cpp` | the `PagedCache` backend and the paged overloads |
| `src/attention/block_allocator.cpp` | refcounts and the FIFO free list |
| `src/attention/paged_kv_cache.cpp` | block tables, CoW, prefix caching, stats |
| `src/attention/attention_kernel.h`, `paged_attention.cpp`, `paged_keys.h` | the shared attention kernel and the paged key source |
| `src/cli/args.h`, `main.cpp` | `--draft`, `--num-draft`, `--ngram` |
| `tests/speculative/`, `tests/paged_kv/` | the suites of §4 |
| `tests/common/tiny_model.h` | the tiny model the suites share |
| `bench/bench_spec.cpp`, `bench/bench_paged.cpp` | the benchmarks of §5 |
| `bench/results/` | the numbers of §5: tables and raw `BENCH` lines |

---

## 8. References

* Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via
  Speculative Decoding.* ICML 2023.
* C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper.
  *Accelerating Large Language Model Decoding with Speculative Sampling.*
  2023.
* W. Kwon et al. *Efficient Memory Management for Large Language Model
  Serving with PagedAttention.* SOSP 2023.
* A. Saxena. *Prompt Lookup Decoding.* 2023.
