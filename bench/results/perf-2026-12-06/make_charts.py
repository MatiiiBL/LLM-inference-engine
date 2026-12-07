"""Charts for perf-2026-12-06.md. Reads the CSVs in ../night-2026-12-06/.
Run: python3 make_charts.py   (needs matplotlib)"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "night-2026-12-06")
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
TXT = "#191919"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc",
                     "axes.labelcolor": TXT, "xtick.color": GRAY, "ytick.color": GRAY,
                     "axes.spines.top": False, "axes.spines.right": False})

def rows(name):
    with open(os.path.join(DATA, name)) as f:
        return list(csv.DictReader(f))

def pct(s):
    s = s.strip()
    return float(s[:-1]) / 100 if s.endswith("%") else float(s) - 1

def save(fig, stem):
    for ext in ("svg", "png"):
        fig.savefig(os.path.join(HERE, f"{stem}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)

# 1. Every new/base ratio per bench, marker filled when both spreads < 30%.
benches = [("model.csv", "Whole model\n(bench + CLI)"), ("ops.csv", "Attention op"),
           ("paged.csv", "Paged KV"), ("spec.csv", "Speculative")]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for i, (fn, label) in enumerate(benches):
    for j, r in enumerate(rows(fn)):
        try:
            ratio = float(r["ratio"]) if "ratio" in r and r["ratio"] else None
        except ValueError:
            ratio = None
        if ratio is None:
            continue
        # The CLI kvbf16 rows compare new-bf16-cache against new-f32-cache,
        # not new against base, so they do not belong on a new/base chart.
        if "base=new" in r["config"]:
            continue
        sb, sn = pct(r["spread_base"]), pct(r["spread_new"])
        tight = max(sb, sn) < 0.30
        y = i + ((j * 37) % 100 - 50) / 220
        ax.plot(ratio, y, "o", ms=6, mfc=BLUE if tight else "white",
                mec=BLUE, mew=1.2, alpha=0.9)
ax.set_xscale("log")  # so 0.8x and 1.25x sit the same distance from 1
ticks = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5]
ax.set_xticks(ticks, [f"{t:g}" for t in ticks]); ax.minorticks_off()
ax.axvline(1.0, color=GRAY, lw=1)
ax.axvspan(0.9, 1.1, color="#eeeeee", zorder=0)
ax.set_yticks(range(len(benches)), [b[1] for b in benches])
ax.invert_yaxis()
ax.set_xlabel("new / base, log scale  (>1 = new faster; best-of-batches per arm)")
ax.set_title("New/base ratios (kvbf16-vs-kvf32 rows excluded); filled = both spreads < 30%",
             loc="left", color=TXT, fontsize=10)
ax.text(1.1, 3.45, " ±10% band", ha="left", color=GRAY, fontsize=8)
save(fig, "ratios_all")

# 2. Night run vs serial re-run for the three claims the verifier re-measured.
claims = ["Model prefill p2048, 1 thread", "Decode attention ctx 4096, 1 thread",
          "Decode attention ctx 4096, 10 threads"]
night = [1.363, 0.825, 1.483]
rerun = [1.18, 1.09, 1.82]
fig, ax = plt.subplots(figsize=(7.5, 2.6))
for k, (a, b) in enumerate(zip(night, rerun)):
    ax.plot([a, b], [k, k], color="#cccccc", lw=2, zorder=1)
    ax.plot(a, k, "o", ms=8, color=BLUE, zorder=2, label="night batch" if k == 0 else None)
    ax.plot(b, k, "o", ms=8, color=ORANGE, zorder=2, label="re-run" if k == 0 else None)
    ax.text(max(a, b) + 0.03, k, f"{a:.2f} → {b:.2f}", va="center", color=TXT, fontsize=9)
ax.axvline(1.0, color=GRAY, lw=1)
ax.set_yticks(range(3), claims); ax.invert_yaxis()
ax.set_xlim(0.7, 2.1)
ax.set_xlabel("new / base")
ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.set_title("Same claim, two runs: best-of-N ratios moved by 0.18-0.34\n(re-run = best of 3 batches per arm)", loc="left",
             color=TXT, fontsize=10)
save(fig, "rerun_drift")

# 3. Profile: attention share of busy samples (single runs, 4 threads).
phases = ["Decode ~2048 ctx", "Prefill 1024"]
base, new = [31.2, 18.3], [29.4, 15.2]
fig, ax = plt.subplots(figsize=(6, 2.4))
h = 0.36
for k in range(2):
    ax.barh(k - h / 2 - 0.01, base[k], h, color=BLUE, label="base" if k == 0 else None)
    ax.barh(k + h / 2 + 0.01, new[k], h, color=ORANGE, label="new" if k == 0 else None)
    ax.text(base[k] + 0.5, k - h / 2, f"{base[k]}%", va="center", fontsize=8, color=TXT)
    ax.text(new[k] + 0.5, k + h / 2, f"{new[k]}%", va="center", fontsize=8, color=TXT)
ax.set_yticks(range(2), phases); ax.invert_yaxis()
ax.set_xlabel("attention share of busy CPU samples (sample(1), 2 runs per arm summed)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
save(fig, "profile_attention_share")
