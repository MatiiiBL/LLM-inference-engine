# Profile: New (MatiiiBL/inference-perf-on-spec, b327e02) vs Base (19c2c22)

Taken 2026-12-07 00:01–00:05, after all the bench batches. Runs were serial with only one of our processes at a time. The machine was shared with the VLA fine-tune and other sessions, and the 1-minute load average was 5.5–7.5. The load before and after each run is in `raw/prof_*.load.log`.

## Method
- Tool: `sample(1)` at a 1 ms interval, all threads. Raw exports are in `raw/prof_{decode,prefill1024}_{base,new}_r{1,2}.sample.txt`. The script is `prof.sh` and the parser is `prof_parse.py`, both copied into `raw/`.
- **Decode at ~2048 context:** the `minillm` CLI with default weights (auto → bf16), an f32 KV cache, `--threads 4`, a 1866-token prompt and `--max-tokens 400 --ignore-eos`. Sampling starts when the first token reaches stdout, so prefill is excluded. It runs for 6 s, which covers context ≈1866→~2200.
- **Prefill at 1024:** `minillm_bench --filter model.prefill --prompt-tokens 1024 --threads 4 --samples 12`. Sampling waits 3 s to skip the load, then runs for 8 s.
- Each configuration ran twice (r1, r2), interleaved base/new, and the counts below are summed over both runs. "Self" is the sample's "top of stack" count. "Busy" excludes threads blocked in `__psynch_cvwait`. Pool spin time (`__thread_proxy` and the `mach_continuous_time`/`clock_gettime` deadline checks) is counted as busy.
- Attention share = the self samples of every `attention_detail::*` symbol ÷ the busy samples. These are CPU-sample shares, not wall-time per token.

## Throughput during the profiled runs (noisy, shared machine)
| run | base | new |
|---|---|---|
| decode tok/s, CLI (r1, r2) | 52.9, 59.3 | 37.3, 54.3 |
| prefill-1024 tok/s, bench median (r1, r2) | 322, 365 | 421, 408 |

Only 2 runs each under load, so these are indicative only. Use the interleaved bench batches for the real ratios.

## Attention share
| phase | base | new |
|---|---|---|
| decode (~2048 ctx, 4 thr) | 31.2% of busy (27.9% of all) | 29.4% of busy (26.9% of all) |
| prefill 1024 (4 thr) | 18.3% of busy (17.6% of all) | 15.2% of busy (14.7% of all) |

In prefill, New sends most of the attention work through the 2-row paired kernels (`run_scores<2,3>`, `run_weighted_sum<2,3>`), and attention's share drops from 18.3% to 15.2%. In decode the split-K kernels (`run_scores<1,3>` and `run_weighted_sum<1,3>`) take about the same share as Base's `attend` lambdas (29.4% vs 31.2%). After attention, decode is dominated by `matmul_decode` (~43–44%) and pool spinning/timing (~20%).

## Top-15 by self samples

### decode base: samples=24995 idle(blocked)=2623 busy=22372  attention self=6971 = 31.2% of busy, 27.9% of all
| # | function (self) | samples | % busy |
|---|---|---|---|
| 1 | `fn<ops::detail::matmul_decode(…)::$_0 const>, void (…)>::operator(…)(…)` | 9923 | 44.4 |
| 2 | `attention_detail::attend<3ll, attention_detail::ContiguousKeys>(…)::'lambda'(…)::operator(…)(…) const` | 3556 | 15.9 |
| 3 | `attention_detail::attend<3ll, attention_detail::ContiguousKeys>(…)::'lambda0'(…)::operator(…)(…) const` | 3085 | 13.8 |
| 4 | `std::__thread_proxy[abi:nqe220106]<std::tuple<std::unique_ptr<std::__thread_struct>, Pool::start(…)::'lambda'(…)>>(…)` | 2874 | 12.8 |
| 5 | `mach_continuous_time` | 883 | 3.9 |
| 6 | `Pool::run(…)` | 444 | 2.0 |
| 7 | `clock_gettime` | 334 | 1.5 |
| 8 | `attention_detail::attend<3ll, attention_detail::ContiguousKeys>(…)` | 330 | 1.5 |
| 9 | `clock_gettime_nsec_np` | 195 | 0.9 |
| 10 | `mach_timebase_info` | 124 | 0.6 |
| 11 | `keep(…)` | 101 | 0.5 |
| 12 | `Pool::run_chunks(…)` | 59 | 0.3 |
| 13 | `__psynch_cvsignal` | 57 | 0.3 |
| 14 | `DYLD-STUB$$std::chrono::steady_clock::now(…)` | 52 | 0.2 |
| 15 | `fn<void ops::parallel_units<ops::silu_mul(…)::$_0>(…)::'lambda'(…) const>, void (…)>::operator(…)(…)` | 44 | 0.2 |

### decode new: samples=25123 idle(blocked)=2131 busy=22992  attention self=6766 = 29.4% of busy, 26.9% of all
| # | function (self) | samples | % busy |
|---|---|---|---|
| 1 | `fn<ops::detail::matmul_decode(…)::$_0 const>, void (…)>::operator(…)(…)` | 9923 | 43.2 |
| 2 | `attention_detail::run_scores<1ll, 3ll, float>(…)::'lambda'<long long $N>(…)::operator(…)<8ll>(…) const` | 3282 | 14.3 |
| 3 | `attention_detail::for_each_slice<3ll, void attention_detail::run_weighted_sum<1ll, 3ll, float>(…)::'lambda'<long long $N>(…)>(…)` | 2899 | 12.6 |
| 4 | `std::__thread_proxy[abi:nqe220106]<std::tuple<std::unique_ptr<std::__thread_struct>, Pool::start(…)::'lambda'(…)>>(…)` | 2774 | 12.1 |
| 5 | `mach_continuous_time` | 1027 | 4.5 |
| 6 | `clock_gettime` | 641 | 2.8 |
| 7 | `Pool::run(…)` | 618 | 2.7 |
| 8 | `attention_detail::attend_keys<1ll, 3ll, attention_detail::ContiguousKeys<float>>(…)` | 487 | 2.1 |
| 9 | `__write_nocancel` | 252 | 1.1 |
| 10 | `clock_gettime_nsec_np` | 225 | 1.0 |
| 11 | `mach_timebase_info` | 140 | 0.6 |
| 12 | `keep(…)` | 112 | 0.5 |
| 13 | `Pool::run_chunks(…)` | 80 | 0.3 |
| 14 | `DYLD-STUB$$std::chrono::steady_clock::now(…)` | 54 | 0.2 |
| 15 | `__psynch_cvsignal` | 47 | 0.2 |

### prefill1024 base: samples=38325 idle(blocked)=1509 busy=36816  attention self=6730 = 18.3% of busy, 17.6% of all
| # | function (self) | samples | % busy |
|---|---|---|---|
| 1 | `fn<ops::matmul(…)::$_0 const>, void (…)>::operator(…)(…)` | 26566 | 72.2 |
| 2 | `attention_detail::attend<3ll, attention_detail::ContiguousKeys>(…)::'lambda'(…)::operator(…)(…) const` | 3503 | 9.5 |
| 3 | `attention_detail::attend<3ll, attention_detail::ContiguousKeys>(…)::'lambda0'(…)::operator(…)(…) const` | 2382 | 6.5 |
| 4 | `std::__thread_proxy[abi:nqe220106]<std::tuple<std::unique_ptr<std::__thread_struct>, Pool::start(…)::'lambda'(…)>>(…)` | 1531 | 4.2 |
| 5 | `attention_detail::attend<3ll, attention_detail::ContiguousKeys>(…)` | 845 | 2.3 |
| 6 | `mach_continuous_time` | 523 | 1.4 |
| 7 | `Pool::run(…)` | 310 | 0.8 |
| 8 | `clock_gettime` | 289 | 0.8 |
| 9 | `fn<void ops::parallel_units<ops::silu_mul(…)::$_0>(…)::'lambda'(…) const>, void (…)>::operator(…)(…)` | 232 | 0.6 |
| 10 | `clock_gettime_nsec_np` | 117 | 0.3 |
| 11 | `mach_timebase_info` | 85 | 0.2 |
| 12 | `fn<ops::rmsnorm(…)::$_0 const>, void (…)>::operator(…)(…)` | 73 | 0.2 |
| 13 | `Pool::run_chunks(…)` | 67 | 0.2 |
| 14 | `fn<void ops::parallel_units<ops::add(…)::$_0>(…)::'lambda'(…) const>, void (…)>::operator(…)(…)` | 54 | 0.1 |
| 15 | `_platform_memset` | 54 | 0.1 |

### prefill1024 new: samples=38336 idle(blocked)=1127 busy=37209  attention self=5648 = 15.2% of busy, 14.7% of all
| # | function (self) | samples | % busy |
|---|---|---|---|
| 1 | `fn<ops::matmul(…)::$_0 const>, void (…)>::operator(…)(…)` | 28024 | 75.3 |
| 2 | `attention_detail::run_scores<2ll, 3ll, float>(…)::'lambda'<long long $N>(…)::operator(…)<4ll>(…) const` | 1990 | 5.3 |
| 3 | `attention_detail::for_each_slice<6ll, void attention_detail::run_weighted_sum<2ll, 3ll, float>(…)::'lambda'<long long $N>(…)>(…)` | 1536 | 4.1 |
| 4 | `std::__thread_proxy[abi:nqe220106]<std::tuple<std::unique_ptr<std::__thread_struct>, Pool::start(…)::'lambda'(…)>>(…)` | 1504 | 4.0 |
| 5 | `attention_detail::attend_keys<2ll, 3ll, attention_detail::ContiguousKeys<float>>(…)` | 817 | 2.2 |
| 6 | `attention_detail::run_scores<1ll, 3ll, float>(…)::'lambda'<long long $N>(…)::operator(…)<8ll>(…) const` | 621 | 1.7 |
| 7 | `mach_continuous_time` | 572 | 1.5 |
| 8 | `attention_detail::for_each_slice<3ll, void attention_detail::run_weighted_sum<1ll, 3ll, float>(…)::'lambda'<long long $N>(…)>(…)` | 536 | 1.4 |
| 9 | `Pool::run(…)` | 369 | 1.0 |
| 10 | `fn<void ops::parallel_units<ops::silu_mul(…)::$_0>(…)::'lambda'(…) const>, void (…)>::operator(…)(…)` | 247 | 0.7 |
| 11 | `clock_gettime` | 221 | 0.6 |
| 12 | `clock_gettime_nsec_np` | 132 | 0.4 |
| 13 | `attention_detail::attend_keys<1ll, 3ll, attention_detail::ContiguousKeys<float>>(…)` | 84 | 0.2 |
| 14 | `mach_timebase_info` | 80 | 0.2 |
| 15 | `Pool::run_chunks(…)` | 77 | 0.2 |
