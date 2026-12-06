# Speculative decoding and a paged KV cache: design

This is the design behind the header commit "speculative + paged KV header
commit". The headers are the contract: `include/minillm/speculative.h`,
`include/minillm/paged_kv_cache.h`, and additions to `model.h` and
`sampler.h`. This note explains why they look the way they do, which
invariants the implementations must keep, how the tests must prove them, and
who owns which file.

`docs/` is local-only (gitignored), so this note lives in `design/`, which is
tracked.

---

## 1. Scope

| Piece | What | Where |
| --- | --- | --- |
| Verification pass | `Model::forward_all`: logits for every token of a pass, at most `kMaxForwardAllTokens = 32` | `model.h`, implemented in this commit |
| Exact distributions | `Sampler::distribution`, `sample_from`, `uniform` | `sampler.h` |
| Speculative decoding | `verify_draft_token`, `DraftSource`, `DraftModel`, `NgramDraft`, `SpeculativeDecoder`, stats | `speculative.h` |
| Paged KV cache | `BlockAllocator`, `PagedKVCache` (block tables, fork, copy-on-write, prefix caching, stats), `paged_attention` | `paged_kv_cache.h` |
| Paged passes | `Model::forward` / `forward_all` taking `(PagedKVCache&, SeqId, ...)` | `model.h` |
| Benchmarks | `minillm_bench_spec`, `minillm_bench_paged` | `bench/` |

The only checkpoint on this machine is SmolLM2-135M, so the draft model is a
**Q8_0 copy of SmolLM2-135M** drafting for the F32 or BF16 target, plus the
model-free **n-gram (prompt lookup) drafter**. Nothing in the API assumes it:
`DraftModel` takes any `Model` whose vocabulary matches the target's, so
SmolLM2-135M drafting for SmolLM2-360M works unchanged once that checkpoint
is downloaded.

Out of scope: batching several sequences into one pass, preemption and
swapping, and speculative decoding *on* the paged cache (the decoder uses the
target's own cache). The paged cache is a single-sequence-per-pass design,
like the rest of the engine. Its value here is memory: block-granular
allocation, prefix sharing, and measuring both.

---

## 2. Speculative decoding

### 2.1 State and one step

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

One step emits `j + 1` tokens for one target pass. The rewind is just a
length: the cache already holds correct keys for positions `[0, N + j)`, and
the positions of rejected drafts are overwritten by the next pass
(`Model::forward` with a `start_pos` below the cache length, or
`kv_cache().set_seq_len`). The model.h contract for `forward()` now says so.

The step's details:

* `k' = min(num_draft, tokens still wanted - 1, room in the cache)`. With
  `k' <= wanted - 1` a step never produces more tokens than wanted, so
  `max_tokens` never cuts a step short (only eos can), and verification never
  writes past position `prompt + max_tokens - 2`. The target is sized exactly
  as for plain generation.
* The prefill feeds `prompt[0, N-1)`, and the first step feeds the prompt's
  last token with the first drafts. Every step then has the same shape, and
  a one-token prompt needs no special case.
* Row `i` of the verification pass is processed with history
  `x + d_1..d_i`, which is what plain sampling's repetition penalty would see
  at that position.
* If the drafter proposes nothing (`NgramDraft` without a match), the step is
  a plain decode step: `forward_all` of one token and the bonus draw.

### 2.2 Why the output is exact

For one position, with draft token `d ~ q`:

```
P(emit x) = q(x) · min(1, p(x)/q(x))  +  P(reject) · r(x)
          = min(p(x), q(x))           +  (1 - Σ_y min(p(y), q(y))) · r(x)
r(x)      = max(p(x) - q(x), 0) / Σ_y max(p(y) - q(y), 0)
```

and `Σ max(p - q, 0) = 1 - Σ min(p, q)`, so the second term is
`max(p(x) - q(x), 0)`, and `P(emit x) = min(p, q) + max(p - q, 0) = p(x)`.
By induction over positions, the emitted sequence has exactly the target's
autoregressive distribution (Leviathan et al. 2023, Theorem 1). Nothing about
`q` matters except that `d` really was drawn from it, which is why
`DraftProposal::probs` must be the distribution the drafter drew from, and
why a deterministic drafter reports one-hot (empty `probs`).

The first line also assumes that the acceptance test's uniform `u` is
independent of `d`. Two `mt19937_64` streams seeded alike break that: the
first draft's index and the `u` that tests it would be the same output, and
acceptance and the emitted distribution both drift (on the tiny test model,
first-draft acceptance 0.53 against 1 - TV = 0.49, and a chi-square of
15,509 against a critical value of 492). The CLI hands the draft and the
decoder the same `SamplingParams`, so `DraftModel` seeds its RNG with
`splitmix64(seed)` rather than the seed itself, and a test builds the pair
from one set of params, as the CLI does.

The `p` in that argument must be **exactly** the distribution plain sampling
draws from, so `Sampler::distribution` reuses `sample()`'s stages (repetition
penalty, temperature, top-k, top-p, softmax) line for line. Its
special cases match too: wherever `sample()` returns without drawing (greedy,
all `-inf`/NaN, a `+inf` logit), `distribution()` is one-hot at that id.

Two consequences worth stating in the README:

* The same seed does **not** give the same ids as a plain run. The RNG is
  consumed differently (one uniform per tested draft token, one draw per
  replacement or bonus). Only the distribution is the same, and the tests
  check the distribution.
* Greedy is the degenerate case: `p` is one-hot at the argmax, so a draft
  token is accepted iff it is the argmax, and the replacement or bonus is the
  argmax. The decoder short-circuits it with no RNG use.

### 2.3 Greedy equality, and a measured caveat

The greedy claim is "every id is the argmax of the target's logits for its
position *as forward_all computes them*". Whether that equals plain greedy
decoding (one-token `forward()` passes) id for id depends on whether the
verification pass reproduces the decode pass's logits bit for bit. It does
not. Measured on SmolLM2-135M in this commit (release build, 2 threads,
`forward_all` of `k + 1` tokens against `k + 1` one-token passes at the same
positions):

| weights | rows bitwise equal | max abs logit difference |
| --- | --- | --- |
| F32 | 0 of k+1, for k = 1, 4, 8, 24, 31 | 2.1e-5 to 4.6e-5 |
| BF16 | 0 of k+1 | 2.9e-5 to 9.0e-5 |
| Q8_0 | all for k = 1, 4; none for k >= 8 | 0, then 6.5e-5 |

`ops::matmul` reassociates differently at different row counts, which the
ops.h contract allows. These differences are a fraction of `tol::kLogits`,
and the plain engine already reproduces torch's 64 greedy ids despite larger
differences from torch, so an argmax flip needs a near-tie of about 1e-4. The
consequences:

* The greedy test compares speculative ids with plain greedy ids **and** with
  the oracle's `p*_greedy_ids.npy`, exactly. On the oracle prompts both should
  hold. A failure must print the target's top-2 logit margin at the first
  divergence, so that a genuine near-tie can be told apart from a bug.
* The README must not say "bit-identical". It can say "identical to greedy
  decoding up to argmax ties within floating-point reassociation (logit
  differences below 1e-4)", with the table above.
* A batch-invariant kernel mode would make it exact by construction. That is
  a kernel project of its own, not part of this one.

### 2.4 Drafters

**DraftModel** (`Model&` + its own `SamplingParams` and RNG). Its KV cache is
its state. `propose(context, k)`:

1. `lcp` = longest common prefix of the ids its cache holds and `context`,
   capped at `context.size() - 1`. This rewinds rejected drafts and needs no
   accept/reject callback from the decoder, because the context alone says
   what survived.
2. Feed `context[lcp, N)` in one `forward()`: the prompt on the first call,
   usually one or two tokens after that (two after a fully accepted step,
   since `d_k` was never fed).
3. For `i = 1..k`: `q_i = distribution(logits, context + d_<i)`,
   `d_i = sample_from(q_i)` (the argmax under greedy, with empty `probs`), then
   one single-token `forward()` unless `i == k`.

That is `k` draft passes per step, reported in `DraftProposal::forward_passes`.
The draft must hold `context.size() + k - 1` positions. Near the end of its
cache it proposes fewer.

**NgramDraft(max_ngram = 3, min_ngram = 1)**. For `n` from `max_ngram` down
to `min_ngram`: find the most recent earlier occurrence of the context's last
`n` tokens and propose up to `k` tokens that followed it. It is
deterministic, so `probs` stays empty (one-hot), there is no RNG, and it costs
no forward pass. It is O(N·n) per step, which is negligible against a pass.

### 2.5 What speedup to expect (to check, not to quote)

With per-token acceptance rate `α` and `k` drafts, the expected tokens per
step are `(1 - α^(k+1)) / (1 - α)`. A step costs one verification pass, about
one decode pass while decode is bandwidth-bound and `k + 1` is small, plus `k`
draft passes at relative cost `c`:

```
speedup ≈ (1 - α^(k+1)) / ((1 - α) · (1 + k·c))
```

* Q8_0 self-draft: `α` should be high, since Q8_0's KL from fp32 is about
  1e-2. But `c` is the Q8_0/F32 decode-time ratio, not the 1/3 of a model a
  third the size, so the gain is modest. Against a BF16 target it is smaller
  still. `minillm_bench_spec` measures `α` and `c` and reports the ratio. The
  write-up should show this honestly: a same-size quantized draft is the
  worst case for speculative decoding, and a 135M draft for a 360M target
  is the natural next experiment.
* N-gram: `c ≈ 0`, so any acceptance is profit. It is large on text that
  copies its context and close to 1x elsewhere. The bench needs both kinds of
  prompt.

### 2.6 Stats

`SpeculativeStats`: steps, target passes (prefills included), draft passes,
generated, proposed, accepted, `accepted_per_step[j]` (histogram over
`j = 0..k`), and `tested_at[i]` / `accepted_at[i]` (acceptance by depth;
draft `i` is only tested when all earlier ones were accepted). Derived values
are `acceptance_rate() = accepted / proposed` and
`tokens_per_step() = generated / steps`. These give "acceptance rate vs
draft size" directly.

---

## 3. Paged KV cache

### 3.1 Layout

```
K pool, V pool: [n_layers, n_blocks, block_size, n_kv_heads, head_dim]  F32

 sequence A  len 37, block_size 16         sequence B = fork(A), then append 5
 block_table [ 4, 9, 2 ]                    block_table [ 4, 9, 7 ]
                │  │  └─ slots 0..4 used          │  │  └─ copy-on-write of 2
                │  └──── full, refcount 2         │  └──── shared
                └─────── full, refcount 2         └─────── shared
```

Block `b` of layer `l` is one contiguous `[block_size, n_kv_heads, head_dim]`
run, the same layout as `block_size` positions of a `KVCache` layer. One
block id covers all layers. The pool is allocated uninitialized at
construction and never resized (as vLLM preallocates GPU memory). It is
allocated with `new float[]`, not `Tensor::empty`, which zero-fills and so
would make every page resident at once. Pages become resident as blocks
are first written, but the FIFO free list (§3.2) hands out every block in
turn under churn, so a long-running cache ends up holding its whole pool.
What paging saves is the size of the pool a workload needs, the blocks in
use at its peak, which is what the bench reports.

### 3.2 Allocator

`BlockAllocator` holds refcounts plus a FIFO free list (intrusive doubly
linked list, all operations O(1)). FIFO matters for prefix caching: a released
block keeps its cached contents until it is handed out again, so the queue
order is the eviction order, least recently released first. `acquire(id)`
takes a particular free block out of the middle of the queue. That is how a
prefix-cache hit revives a released block.

### 3.3 Invariants (paged_kv_cache.h states them)

1. `block_table(seq).size() == ceil(length / block_size)`.
2. refcount(b) = number of table entries naming `b`; free iff 0.
3. A block is written only with refcount 1 and not in the prefix cache.
   `append()` copies the block holding `start` first if either fails (the copy
   carries slots `[0, start % block_size)` of every layer).
4. A cached block is full, holds exactly the K/V of the token prefix it is
   indexed under, and is never written again.
5. Positions `[0, length)` are `tokens(seq)`, once written.

The test suite checks all five after every step of a random operation
sequence, against a naive model.

### 3.4 Write protocol and rollback

```
cache.append(seq, start, tokens)   // truncate to start, CoW, allocate; length = start + n
k_slot / v_slot(seq, layer, pos)   // the pass writes every new position
cache.commit(seq)                  // full blocks enter the prefix cache
```

`truncate(seq, len)` is the rollback. Blocks past the new end lose a
reference. A block that becomes partial stays shared or cached, and the next
append copies it (invariant 3). So a cached block is immutable forever,
without truncate having to unregister anything. `k_slot` throws
`std::logic_error` if invariant 3 would break, so a missing CoW is a test
failure and never a silent corruption of another sequence.

### 3.5 Prefix caching (vLLM's automatic prefix caching)

* At `commit`, each full block not yet cached is indexed by a hash of
  (parent block's key, the block's tokens).
* `create_with_prefix(tokens)` walks blocks from position 0, looks each
  up, and **compares tokens exactly** (a hash collision must never share
  keys). It retains or acquires the matched blocks. `m` = matched positions,
  capped at `tokens.size() - 1`, so the pass that yields the next logits
  always runs. vLLM does the same.
* Eviction: `allocate()` takes the longest-free block. If it was cached, its
  index entry goes, and so must every lookup path through it. Suggested: each
  cached block records (parent id, parent's generation), and evicting a block
  bumps its generation, so children registered under an old generation never
  match.
* Duplicates are kept. A capped hit on a block-aligned prompt copies the
  last matched block before its final slot is recomputed, and `commit`
  caches the copy under the same key, parent and tokens as the original
  (as do two requests that compute one prompt at once). Like vLLM's blocks
  of equal hash, the copy costs no capacity (cached blocks are free
  blocks), a lookup takes the oldest, and the copy serves once that is
  evicted. It is not merged with the original: its last slot came from
  another pass, so the bits may differ, and children computed over one
  must not hang off the other.
* This is the most involved part. Paged forward, fork and CoW come first,
  prefix caching second. If it does not land, the API still stands
  (`prefix_caching = false`) and the gap is reported.

### 3.6 The model's paged pass

`Model::forward(PagedKVCache&, SeqId, tokens, start_pos)` runs the same layer
loop as `forward()`. This commit factors it out as `Model::Impl::run()`
(`src/model/model_impl.h`), which reaches keys and values only through a
`model_detail::KvBackend`:

```
new_rows(layer, stage_k, stage_v) -> (k, v)   where k_proj / v_proj write [n, kv_dim]
attend(layer, q, scale, out)                  attention over [0, start_pos + n)
```

The model's own cache returns views of its slots (projected in place, as
before; nothing is staged). The paged backend returns the arena's staging
tensors, copies them into `k_slot`/`v_slot` in `attend()`, and calls
`paged_attention`. So the layer loop exists once, and a paged pass can differ
from a contiguous one only in attention's reassociation.

`paged_attention` must match `ops::attention` on `gather()`'s contiguous copy
within `tol::kAttention`. The intended implementation shares attention.cpp's
online-softmax kernel (it already walks keys in blocks of 128 with a running
max and sum), feeding it one cache block at a time. Gather-then-attend is the
fallback and the test reference.

A paged sequence may grow to `max_position_embeddings`. The model's
`max_seq_len` bounds only one pass's tokens (the arena). The Model still
allocates its own contiguous cache for `max_seq_len` positions, so a
paged-only user should construct it with a small `max_seq_len`.

### 3.7 Memory and fragmentation stats

`PagedKVCacheStats` gives used, free, cached and shared blocks,
`logical_tokens` (Σ length), `slots_used` (distinct valid slots),
`slots_allocated`, and bytes per block, pool and used, plus CoW copies and
prefix-hit tokens.

* internal fragmentation = `1 - slots_used / slots_allocated` (only last
  blocks are partial: below `block_size / tokens per sequence`)
* sharing factor = `logical_tokens / slots_used` (> 1 means sharing saves
  memory)

The comparison the bench reports, for B sequences sharing a P-token prompt
with G generated tokens each:

| scheme | KV positions stored |
| --- | --- |
| contiguous, preallocated (`KVCache`, `max_seq_len` each) | `B · max_seq_len` |
| contiguous, exact length | `B · (P + G)` |
| paged, no sharing | `B · ceil((P + G) / bs) · bs` |
| paged, fork / prefix cache | `ceil(P / bs) · bs + B · (≈ G + CoW tail)` |

---

## 4. Tests: what each suite must prove

All tests are deterministic: fixed seeds, statistical bounds with headroom (as
`test_sampler.cpp` already does). No new skips: `ci/run.sh` fails on any
skip not in `PENDING_SKIPS`, so a test needing the checkpoint uses the
existing `MINILLM_SKIP_WITHOUT_ORACLE` paths, which CI provides.

### 4.1 tests/speculative (SPEC)

* `distribution`: one-hot exactly where `sample()` takes no draw. Otherwise
  `sample()`'s empirical frequencies pass chi-square against it for every
  stage combination (temperature, top-k, top-p, penalty, ties).
* `verify_draft_token`: the exact marginal computed from p and q equals p
  (arithmetic, no sampling), and fixed-seed draws pass chi-square against p,
  for q close to, far from, and disjoint from p, and for one-hot q.
* `NgramDraft`: the documented continuation, longest n first, most recent
  occurrence, cut at the end.
* `DraftModel`: after arbitrary rewinds its proposals equal a fresh
  drafter's; `probs` rows are `distribution()` of its logits.
* **Greedy:** speculative ids equal plain greedy ids exactly, for every drafter
  and k in {1, 2, 4, 8}, on the tiny model and on SmolLM2 (oracle prompts;
  ids against `p*_greedy_ids.npy` too), and with a repetition penalty on the
  tiny model.
* **Sampling:** on a tiny model with a small vocabulary (for example 8), with a
  draft model given different weights, enumerate the exact distribution of
  3-token continuations and run fixed-seed speculative generations
  (tens of thousands; the tiny model runs in microseconds). Chi-square at a
  1e-6 critical value, under temperature with top-k / top-p. Added after
  review: a repetition penalty with a draft model (an n-gram draft only
  copies ids the history already penalizes, so it cannot tell which history
  a row was verified with), 4-token continuations at k = 3 so that a step
  tests a third draft, and a draft and a decoder built from one set of
  params, as the CLI builds them.
* Stopping (eos inside an accepted run, `max_tokens`), stats consistency
  (Σ histogram = steps, accepted ≤ proposed), and the target's cache length
  after each step.
* `forward_all`: this commit adds the tiny-model cases to tests/model.
  SPEC adds a SmolLM2 case (rows against one-token passes within
  `tol::kLogits`).

### 4.2 tests/paged_kv (PAGED)

* Allocator: FIFO order, refcounts, `acquire` from the middle, every misuse.
* The five invariants after every operation of a seeded random run, against a
  naive reference that copies each sequence's K/V in full.
* CoW: writes after `fork` never reach the other sequence, and the shared last
  block is copied exactly once.
* Prefix caching: hits reuse blocks matched token for token, a forced hash
  collision never matches, an evicted parent invalidates its children, at
  least one token is always computed, and a duplicate of a cached block
  serves once the original is evicted.
* `paged_attention` against `ref::attention` on `gather()`, for block sizes
  that do and do not divide the length, over shuffled block tables (a fresh
  cache's FIFO would make every table the identity).
* Paged forward: logits and hidden states against the model's own cache
  (tiny, `tol::kLogits`), SmolLM2's 64 greedy ids through the paged cache,
  and two forks diverging after a shared prompt, each equal to its own
  unshared run; a pass that throws midway leaves the sequence at `start_pos`
  with nothing half-written cached.
* Stats on hand-computed cases.

---

## 5. Benchmarks (short runs only)

The machine is in use. Every run is `nice -n 19`, `--threads 1` or `2`, under
about 2 minutes, using interleaved min-of-N batches and reporting **ratios**
measured in the same rounds. Both executables print `BENCH {...}` lines in
`minillm_bench`'s format and live outside `ci/run.sh`'s bench stage.

* `minillm_bench_spec`: plain vs speculative decode tok/s (F32 and BF16
  targets, Q8_0 draft and n-gram); acceptance, tokens per step and acceptance
  by depth against k ∈ {1, 2, 4, 8}; draft cost ratio `c`; peak RSS with and
  without a draft. Real prompts via the tokenizer: one natural, one
  copy-heavy.
* `minillm_bench_paged`: the §3.7 table for a few (B, P, G, block_size);
  fragmentation against block_size ∈ {8, 16, 32, 64}; decode tok/s paged vs
  own cache (ratio).

---

## 6. File ownership

After this commit, the headers, `model_impl.h`, `scratch.h`,
`tests/common/tiny_model.h` and every `CMakeLists.txt` are frozen. A change
to any of them needs the other agent's agreement, through the coordinator.

| File | Owner |
| --- | --- |
| `include/minillm/{model,sampler,speculative,paged_kv_cache}.h` | DESIGN (frozen) |
| `src/model/model_impl.h`, `src/model/scratch.h` | DESIGN (frozen; the shared seam) |
| `src/CMakeLists.txt`, `tests/CMakeLists.txt`, `bench/CMakeLists.txt` | DESIGN (frozen) |
| `tests/common/tiny_model.h` | DESIGN (frozen; additions by agreement) |
| `design/spec-decoding-and-paged-kv.md` | DESIGN, then the write-up |
| `src/speculative/draft_model.cpp`, `ngram_draft.cpp`, `speculative_decoder.cpp` | SPEC |
| `src/sampling/sampler.cpp` (`distribution`, `sample_from`, `uniform`; refactor `sample()` without changing one of its results) | SPEC |
| `src/model/model.cpp` (`forward_all` is implemented here; SPEC owns fixes) | SPEC |
| `tests/speculative/test_speculative.cpp`, `tests/sampling/test_sampler.cpp`, `tests/model/test_model.cpp` | SPEC |
| `bench/bench_spec.cpp` | SPEC |
| `src/cli/args.h`, `src/cli/main.cpp`, `tests/cli/test_cli.cpp` (optional `--draft q8_0\|ngram`, `--num-draft`) | SPEC, stretch |
| `src/attention/block_allocator.cpp`, `paged_kv_cache.cpp`, `paged_attention.cpp` | PAGED |
| `src/attention/attention.cpp` (only to share its kernel with `paged_attention`; `ops::attention`'s results must not change by one bit) | PAGED |
| `src/model/paged_forward.cpp` | PAGED |
| `tests/paged_kv/test_paged_kv_cache.cpp`, `bench/bench_paged.cpp` | PAGED |
| `README.md`, the final write-up | whoever writes it up, after both land |

Each agent builds in its own `build/<name>` directory and commits only its
own paths. The placeholder test case named "header commit: ..." in each new
suite goes once its stubs are implemented.
