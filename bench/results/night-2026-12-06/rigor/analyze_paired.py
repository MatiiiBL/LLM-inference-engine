#!/usr/bin/env python3
"""Summarize paired.csv: per config, median paired speed ratio (new/base; for cli
configs bf16-KV/f32-KV; >1 = faster), 95% bootstrap CI of the median (10k resamples),
fraction of pairs the second variant wins, median 1-min load, and order effect.
usage: analyze_paired.py [paired.csv] [--md]"""
import csv, math, random, statistics, sys, os
from collections import defaultdict
path = next((a for a in sys.argv[1:] if not a.startswith("--")),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "paired.csv"))
rows = defaultdict(list)
for r in csv.DictReader(open(path)):
    try:
        x = float(r["ratio_new_over_base_speed"])
    except ValueError:
        continue
    if math.isfinite(x):
        rows[r["config"]].append((x, float(r["load1"]), r["order"]))
rng = random.Random(12345)
def boot(xs, n=10000):
    meds = sorted(statistics.median(rng.choices(xs, k=len(xs))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]
out = []
for c, v in rows.items():
    xs = [x for x, _, _ in v]
    lo, hi = boot(xs)
    ab = [x for x, _, o in v if o == "AB"]; ba = [x for x, _, o in v if o == "BA"]
    out.append(dict(config=c, n=len(xs), median=statistics.median(xs), ci_lo=lo, ci_hi=hi,
                    win=sum(x > 1 for x in xs) / len(xs),
                    load=statistics.median(l for _, l, _ in v),
                    med_ab=statistics.median(ab) if ab else float("nan"),
                    med_ba=statistics.median(ba) if ba else float("nan")))
hdr = ["config", "n", "median", "ci_lo", "ci_hi", "win", "load", "med_ab", "med_ba"]
if "--md" in sys.argv:
    print("| config | pairs | median ratio | 95% CI | new wins | median load | AB med | BA med |")
    print("|---|---|---|---|---|---|---|---|")
    for o in out:
        print(f"| {o['config']} | {o['n']} | {o['median']:.3f} | [{o['ci_lo']:.3f}, {o['ci_hi']:.3f}] | "
              f"{o['win']:.0%} | {o['load']:.2f} | {o['med_ab']:.3f} | {o['med_ba']:.3f} |")
else:
    print(",".join(hdr))
    for o in out:
        print(",".join(str(o[h]) if isinstance(o[h], (int, str)) else f"{o[h]:.4f}" for h in hdr))
