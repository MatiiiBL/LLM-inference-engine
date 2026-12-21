#!/usr/bin/env python3
"""Figures and tables for docs/distributed.md from run_study.sh output.

    python3 bench/mpi/plot.py bench/results/mpi-*.jsonl [--out docs/figures]

Reads the JSON lines run_study.sh collected (MPIBENCH and MPIPROF), writes
SVG figures to --out and prints the markdown tables the write-up quotes.
Needs matplotlib and numpy.

Model and synthetic statistics are over all repetitions of all rounds of a
configuration: the best repetition (the least disturbed) and the median.
The allreduce sweep takes each run's best of its repetitions, then the
median over runs. Within a section of the study, rounds were interleaved
across configurations, so slow periods on the shared machine hit every
configuration alike rather than biasing one.
"""

import argparse
import collections
import json
import math
import sys

import matplotlib
import matplotlib.patches  # noqa: E402

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# The reference categorical palette, light mode, in its fixed order; text in
# text inks, never in series colours.
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#f2a600"
PREVIEW = False  # --png: also write PNG previews
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"

plt.rcParams.update({
    "svg.fonttype": "none",
    "svg.hashsalt": "minillm",  # stable element ids: same data, same SVG bytes
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.8,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
})

# SmolLM2-135M.
LAYERS, HIDDEN, VOCAB = 30, 576, 49152
DECODE_AR_BYTES = HIDDEN * 4  # one token's [1, hidden] partial sums
PROMPT = 128
PREFILL_AR_BYTES = PROMPT * HIDDEN * 4
LOGITS_BYTES = VOCAB * 4


def load(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("{"):
                    # Older bench builds printed an untimeable memcpy as inf.
                    r = json.loads(line.replace(":inf", ":Infinity"))
                    r["_src"] = path  # one study pass per file
                    rows.append(r)
    return rows


def med(xs):
    return float(np.median(xs))


def select(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def save(fig, out, name):
    path = f"{out}/{name}"
    fig.savefig(path, bbox_inches="tight", metadata={"Date": None})
    if PREVIEW:
        fig.savefig(path[:-4] + ".png", bbox_inches="tight", dpi=110)
    plt.close(fig)
    print(f"wrote {path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Strong scaling (SmolLM2-135M, bf16)
# ---------------------------------------------------------------------------


def strong_runs(rows, weights="bf16"):
    """{(plain, np, threads, phase): [tok_s per rep]}"""
    runs = collections.defaultdict(list)
    for r in select(rows, mode="model", weights=weights, sync_timing=False):
        if not r["label"].startswith("round"):
            continue
        runs[(r["plain"], r["np"], r["threads"], r["phase"])].append(r["tok_s"])
    return runs


def strong_scaling(rows, out):
    """Two numbers per configuration: the best repetition (the least
    disturbed by the rest of the machine: what the configuration can do) and
    the median (what it did amid the noise). Speedups are best over best."""
    runs = strong_runs(rows)
    if (True, 1, 1, "decode") not in runs:
        print("strong scaling: no plain np 1 x 1 thread baseline, skipped", file=sys.stderr)
        return
    best = {k: max(v) for k, v in runs.items()}
    base = {ph: best[(True, 1, 1, ph)] for ph in ("decode", "prefill")}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharey=True)
    series = [
        ("MPI ranks, 1 thread each", S1, "o", [(False, n, 1) for n in (1, 2, 3, 4, 8)], lambda k: k[1]),
        ("threads, one process", S2, "s", [(True, 1, t) for t in (1, 2, 4)], lambda k: k[2]),
        ("2 ranks x 2 threads", S3, "D", [(False, 2, 2)], lambda k: 4),
    ]
    for ax, ph in zip(axes, ("decode", "prefill")):
        ax.plot([1, 8], [1, 8], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(6.3, 6.95, "ideal", color=INK2, rotation=0, fontsize=8)
        for name, color, marker, keys, xof in series:
            pts = [(xof(k), best[k + (ph,)] / base[ph], med(runs[k + (ph,)]) / base[ph])
                   for k in keys if k + (ph,) in runs]
            if not pts:
                continue
            xs, b, m = zip(*pts)
            ax.plot(xs, b, color=color, marker=marker, label=name, zorder=3, markeredgecolor=SURFACE,
                    markeredgewidth=1)
            ax.plot(xs, m, color=color, marker=marker, lw=1, ls=(0, (2, 2)), markerfacecolor=SURFACE,
                    markeredgecolor=color, markeredgewidth=1.2, zorder=3)
        ax.set_title(f"{ph}: {'128-token prompt' if ph == 'prefill' else '64 greedy tokens'}")
        ax.set_xlabel("cores used (ranks x threads)")
        ax.set_xticks([1, 2, 3, 4, 8])
        ax.set_xlim(0.6, 8.6)
        ax.set_ylim(0, 8.4)
    axes[0].set_ylabel("speedup over 1 process, 1 thread")
    axes[1].legend(loc="upper left", fontsize=8)
    axes[1].text(0.02, 0.62, "filled, solid: best repetition\nhollow, dashed: median", transform=axes[1].transAxes,
                 fontsize=8, color=INK2, va="top")
    fig.suptitle("Strong scaling, SmolLM2-135M bf16, one M4 laptop (4 P-cores + 6 E-cores)",
                 x=0.06, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, "strong_scaling.svg")

    n_reps = {k: len(v) for k, v in runs.items()}
    print(f"\n### Strong scaling (SmolLM2-135M, bf16; {min(n_reps.values())}-{max(n_reps.values())} repetitions "
          "per configuration)\n")
    print("| configuration | decode tok/s, best | speedup | median | prefill tok/s, best | speedup | median |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    keys = [(True, 1, 1), (False, 1, 1), (False, 2, 1), (False, 3, 1), (False, 4, 1), (False, 8, 1),
            (True, 1, 2), (True, 1, 4), (False, 2, 2)]
    for k in keys:
        if (k + ("decode",)) not in runs:
            continue
        d, p = best[k + ("decode",)], best[k + ("prefill",)]
        dm, pm = med(runs[k + ("decode",)]), med(runs[k + ("prefill",)])
        name = (f"1 process, {k[2]} thread{'s' if k[2] > 1 else ''}" if k[0]
                else f"{k[1]} rank{'s' if k[1] > 1 else ''} x {k[2]} thread{'s' if k[2] > 1 else ''}")
        print(f"| {name} | {d:.0f} | {d / base['decode']:.2f}x | {dm:.0f} | {p:.0f} | {p / base['prefill']:.2f}x | "
              f"{pm:.0f} |")


def formats(rows):
    """The formats section's own interleaved rounds (label fmt-round*)."""
    fmt = [r for r in select(rows, mode="model", sync_timing=False, plain=False, threads=1)
           if r["label"].startswith("fmt-round")]
    if not fmt:
        return
    print("\n### Weight formats, 1 thread per rank (best repetition, tok/s; speedup over the same format at 1 rank)\n")
    print("| ranks | f32 decode | bf16 decode | q8_0 decode | f32 prefill | bf16 prefill | q8_0 prefill |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for n in (1, 2, 4):
        cells = []
        for ph in ("decode", "prefill"):
            for w in ("f32", "bf16", "q8_0"):
                v = [r["tok_s"] for r in select(fmt, np=n, weights=w, phase=ph)]
                v1 = [r["tok_s"] for r in select(fmt, np=1, weights=w, phase=ph)]
                cells.append(f"{max(v):.0f} ({max(v) / max(v1):.2f}x)" if v and v1 else "-")
        print(f"| {n} | " + " | ".join(cells) + " |")


def overlap(rows):
    """The overlap section's interleaved rounds (label ovl-round*): --overlap K
    against the blocking allreduce (K 1) in the same rounds."""
    ovl = [r for r in select(rows, mode="model", sync_timing=False, plain=False, threads=1)
           if r["label"].startswith("ovl-round")]
    if not ovl:
        return
    print("\n### Overlap: o_proj and down_proj in K chunks, each chunk's MPI_Iallreduce started as soon as it "
          "is computed (bf16, 1 thread per rank)\n")
    print("Speedup is best over best against K 1 at the same rank count. Communication per token is the mean "
          "over ranks of the time inside allreduce calls: MPI_Allreduce at K 1; MPI_Iallreduce, MPI_Test and "
          "MPI_Wait above it. Done early: the share of non-blocking allreduces MPI_Test found complete before "
          "their wait.\n")
    print("| ranks | K | allreduces per decode token | decode tok/s, best (median) | speedup | communication, "
          "ms/token | done early | prefill tok/s, best (median) | speedup |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in sorted({r["np"] for r in ovl}):
        base = {ph: [r["tok_s"] for r in select(ovl, np=n, overlap=1, phase=ph)] for ph in ("decode", "prefill")}
        for k in sorted({r["overlap"] for r in select(ovl, np=n)}):
            cells = []
            dec = select(ovl, np=n, overlap=k, phase="decode")
            pre = select(ovl, np=n, overlap=k, phase="prefill")
            if not dec or not pre:
                continue
            per_tok = [((r["allreduce_s_mean"] + r["iallreduce_issue_s_mean"] + r["iallreduce_wait_s_mean"])
                        / r["tokens"]) for r in dec]
            calls = dec[0]["allreduce_calls"] + dec[0]["iallreduce_calls"]
            early = [r["iallreduce_done_before_wait_mean"] / r["iallreduce_calls"] for r in dec
                     if r["iallreduce_calls"]]
            for v, b in ((dec, base["decode"]),):
                t = [r["tok_s"] for r in v]
                cells.append(f"{max(t):.0f} ({med(t):.0f})")
                cells.append(f"{max(t) / max(b):.2f}x")
            cells.append(f"{1e3 * med(per_tok):.3f}")
            cells.append(f"{100 * med(early):.0f}%" if early else "-")
            t = [r["tok_s"] for r in pre]
            cells.append(f"{max(t):.0f} ({med(t):.0f})")
            cells.append(f"{max(t) / max(base['prefill']):.2f}x")
            print(f"| {n} | {k} | {calls / dec[0]['tokens']:.0f} | " + " | ".join(cells) + " |")


# ---------------------------------------------------------------------------
# Communication / compute breakdown (sync-timing runs)
# ---------------------------------------------------------------------------


def parts(r):
    """Seconds, mean over ranks: compute, allreduce transfer, waiting for
    the slowest rank, the sync barriers' own latency, logits allgather.

    A sync-timing wait is the time to the last rank's arrival plus one idle
    barrier's latency (measured per run as barrier_us); the latter is the
    instrument's cost, not imbalance, and is split out."""
    mean_rank = float(np.mean(r["rank_s"]))
    transfer, wait, gather = r["allreduce_s_mean"], r["wait_s_mean"], r["allgather_s_mean"]
    barrier = min(wait, r.get("syncs", 0) * r.get("barrier_us", 0.0) * 1e-6)
    return mean_rank - transfer - wait - gather, transfer, wait - barrier, barrier, gather


def breakdown(rows, out):
    sec = [r for r in select(rows, mode="model", weights="bf16", threads=1) if r["label"].startswith("sync-round")]
    sync = select(sec, sync_timing=True)
    nps = sorted({r["np"] for r in sync})
    if not nps:
        print("breakdown: no sync-timing runs, skipped", file=sys.stderr)
        return
    # The no-MPI baseline from the same interleaved rounds.
    plain = {ph: [r["wall_s"] / r["tokens"] for r in select(sec, plain=True, phase=ph)]
             for ph in ("decode", "prefill")}
    labels = ["compute", "allreduce transfer", "waiting for slowest rank", "sync barrier (instrument)",
              "logits allgather"]
    colors = [S1, S2, S3, "#bdbdbd", S4]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    table = []
    for ax, ph in zip(axes, ("decode", "prefill")):
        xs = []
        stacks = []
        if plain[ph]:
            xs.append("1\n(no MPI)")
            stacks.append([min(plain[ph]) * 1e3, 0, 0, 0, 0])
        for n in nps:
            # The least-disturbed repetition: the one with the shortest wall time.
            r = min(select(sync, np=n, phase=ph), key=lambda r: r["wall_s"])
            stacks.append(list(np.array(parts(r)) / r["tokens"] * 1e3))
            xs.append(str(n))
            tot = sum(stacks[-1])
            table.append((ph, n, *stacks[-1], tot))
        stacks = np.array(stacks)
        bottom = np.zeros(len(xs))
        for i in range(len(labels)):
            ax.bar(xs, stacks[:, i], bottom=bottom, color=colors[i], width=0.62, edgecolor=SURFACE,
                   linewidth=1.5, label=labels[i], zorder=3)
            bottom += stacks[:, i]
        for x, tot in zip(xs, bottom):
            ax.text(x, tot, f"{tot:.2f}" if tot < 10 else f"{tot:.1f}", ha="center", va="bottom",
                    fontsize=8, color=INK)
        ax.set_title(f"{ph}: ms per token")
        ax.set_xlabel("ranks (1 thread each)")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, bottom.max() * 1.15)
    axes[0].set_ylabel("ms per token (mean over ranks)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.suptitle("Where a token's time goes (least-disturbed repetition; a barrier before each collective "
                 "splits waiting from transfer)",
                 x=0.06, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, names, loc="lower center", ncol=5, fontsize=8)
    save(fig, out, "breakdown.svg")

    print("\n### Breakdown per token (ms, sync-timing runs, mean over ranks, least-disturbed repetition)\n")
    print("Communication share = (transfer + waiting + allgather) / (total - sync barrier): the sync barriers "
          "exist only in this diagnostic mode.\n")
    print("| phase | ranks | compute | allreduce transfer | waiting for slowest | sync barrier | allgather | total | communication share |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ph, n, c, t, w, b, g, tot in table:
        print(f"| {ph} | {n} | {c:.3f} | {t:.3f} | {w:.3f} | {b:.3f} | {g:.3f} | {tot:.3f} | "
              f"{(t + w + g) / (tot - b):.0%} |")
    bar = [r["barrier_us"] for r in sync if "barrier_us" in r]
    if bar:
        for n in nps:
            v = [r["barrier_us"] for r in select(sync, np=n)]
            print(f"\nIdle MPI_Barrier at {n} ranks: {med(v):.2f} us (median over runs)", end="")
        print()

    # The same, without barriers: what the real runs spend inside collectives.
    print("\n### Time inside collectives in the timed (non-sync) runs\n")
    print("| ranks | decode: collectives share of rank time | prefill |")
    print("|---:|---:|---:|")
    for n in (2, 3, 4, 8):
        cells = []
        for ph in ("decode", "prefill"):
            rs = [r for r in select(rows, mode="model", weights="bf16", sync_timing=False, plain=False, threads=1,
                                    np=n, phase=ph) if r["label"].startswith("round")]
            if not rs:
                cells.append("-")
                continue
            cells.append(f"{med([(r['allreduce_s_mean'] + r['allgather_s_mean']) / np.mean(r['rank_s']) for r in rs]):.0%}")
        print(f"| {n} | {cells[0]} | {cells[1]} |")


# ---------------------------------------------------------------------------
# Allreduce sweep: latency, alpha-beta fit, roofline
# ---------------------------------------------------------------------------


def sweep(rows):
    """{np: (bytes[], t_us[], busbw[], memcpy_gbs[])}, medians over rounds."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in select(rows, mode="allreduce"):
        by[r["np"]][r["bytes"]].append(r)
    out = {}
    for n, sizes in by.items():
        b = np.array(sorted(sizes))
        t = np.array([med([r["t_min_us"] for r in sizes[s]]) for s in b])
        bw = np.array([med([r["busbw_gbs"] for r in sizes[s]]) for s in b])
        mc = np.array([med([r["memcpy_gbs"] for r in sizes[s]]) for s in b])
        out[n] = (b, t, bw, mc)
    return out


def fit_alpha_beta(b, t):
    """alpha: median time of messages <= 256 B (us); beta: least-squares slope
    over messages >= 1 MiB (us per byte). t(n) ~ alpha + n * beta."""
    small = t[b <= 256]
    alpha = float(np.median(small)) if len(small) else float(t[0])
    big = b >= (1 << 20)
    if big.sum() >= 2:
        beta, _ = np.polyfit(b[big], t[big], 1)
    else:
        beta = (t[-1] - alpha) / b[-1]
    return alpha, float(beta)


def interp_t(b, t, n):
    return float(np.exp(np.interp(np.log(n), np.log(b), np.log(t))))


def allreduce_fig(rows, out):
    sw = sweep(rows)
    if not sw:
        print("allreduce: no sweep, skipped", file=sys.stderr)
        return {}
    colors = {2: S1, 4: S2, 8: S3}
    fits = {}
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    ax = axes[0]
    for n in sorted(sw):
        b, t, bw, mc = sw[n]
        alpha, beta = fit_alpha_beta(b, t)
        fits[n] = (alpha, beta)
        c = colors.get(n, S4)
        ax.plot(b, t, color=c, marker="o", markersize=3.5, label=f"{n} ranks", zorder=3)
        model = alpha + b * beta
        ax.plot(b, model, color=c, lw=1, ls=(0, (3, 2)), zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ylo, yhi = ax.get_ylim()
    for x, name in ((DECODE_AR_BYTES, "decode\n2.3 KB"), (PREFILL_AR_BYTES, "prefill\n295 KB")):
        ax.axvline(x, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.text(x * 1.15, yhi / 1.6, name, fontsize=7.5, color=INK2, va="top")
    ax.set_xlabel("message size per rank (bytes)")
    ax.set_ylabel("MPI_Allreduce time (us)")
    ax.set_title("latency: measured (solid), alpha + n*beta fit (dashed)")
    ax.set_xticks([4, 64, 1024, 16384, 1 << 18, 1 << 22, 1 << 26])
    ax.set_xticklabels(["4 B", "64 B", "1 KB", "16 KB", "256 KB", "4 MB", "64 MB"])
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    # Roofs. Bandwidth, per rank count (dotted, the series' colour): every
    # rank's memcpy rate with all of them copying at once, halved, because a
    # copy-in/copy-out transport moves each byte at least twice. Drawn from
    # 4 KB up: below that a timed memcpy loop measures its own overhead.
    # Latency (grey dashes, the largest rank count): bus bytes / alpha.
    lo_all, hi_all = math.inf, 0.0
    for n in sorted(sw):
        b, t, bw, mc = sw[n]
        c = colors.get(n, S4)
        ax.plot(b, bw, color=c, marker="o", markersize=3.5, label=f"{n} ranks", zorder=3)
        big = b >= 4096
        ax.plot(b[big], mc[big] / 2, color=c, lw=1, ls=(0, (1, 1.5)), zorder=2)
        lo_all, hi_all = min(lo_all, bw.min()), max(hi_all, (mc[big] / 2).max(), bw.max())
    n = max(sw)
    b, t, bw, mc = sw[n]
    alpha, beta = fits[n]
    factor = 2 * (n - 1) / n
    ax.plot(b, b * factor / (alpha * 1e-6) / 1e9, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(lo_all / 3, hi_all * 3)
    ylo, yhi = ax.get_ylim()
    ax.text(b[3], b[3] * factor / (alpha * 1e-6) / 1e9 * 2.2, f"latency roof ({n} ranks)", fontsize=7.5,
            color=INK2, rotation=0)
    ax.text(b[-1], yhi / 1.6, "dotted: memcpy / 2 per rank count", fontsize=7.5, color=INK2, ha="right", va="top")
    for x, name in ((DECODE_AR_BYTES, "decode"), (PREFILL_AR_BYTES, "prefill")):
        ax.axvline(x, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.text(x * 1.15, ylo * 1.5, name, fontsize=7.5, color=INK2)
    ax.set_xticks([4, 64, 1024, 16384, 1 << 18, 1 << 22, 1 << 26])
    ax.set_xticklabels(["4 B", "64 B", "1 KB", "16 KB", "256 KB", "4 MB", "64 MB"])
    ax.set_xlabel("message size per rank (bytes)")
    ax.set_ylabel("bus bandwidth (GB/s)")
    ax.set_title("roofline: achieved bus bandwidth vs the two roofs")
    fig.suptitle("MPI_Allreduce on one laptop (Open MPI, shared-memory transport)", x=0.06, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, "allreduce.svg")

    print("\n### Allreduce: alpha-beta fit and the model's operating points\n")
    print("| ranks | alpha (us) | 1/beta (GB/s) | ridge alpha/beta | decode 2.3 KB: t (us), busbw | prefill 295 KB: t (us), busbw | memcpy GB/s at 295 KB |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for n in sorted(sw):
        b, t, bw, mc = sw[n]
        alpha, beta = fits[n]
        factor = 2 * (n - 1) / n
        td, tp = interp_t(b, t, DECODE_AR_BYTES), interp_t(b, t, PREFILL_AR_BYTES)
        mcp = float(np.exp(np.interp(np.log(PREFILL_AR_BYTES), np.log(b), np.log(mc))))
        print(f"| {n} | {alpha:.2f} | {1e-3 / beta:.1f} | {alpha / beta / 1024:.0f} KB | "
              f"{td:.2f}, {DECODE_AR_BYTES * factor / td / 1e3:.2f} GB/s | "
              f"{tp:.1f}, {PREFILL_AR_BYTES * factor / tp / 1e3:.1f} GB/s | {mcp:.0f} |")
    return fits


# ---------------------------------------------------------------------------
# Weak scaling (synthetic)
# ---------------------------------------------------------------------------


def weak_scaling(rows, out):
    syn = [r for r in select(rows, mode="synthetic", sync_timing=False) if r["label"].startswith("round")]
    nps = sorted({r["np"] for r in syn})
    if 1 not in nps:
        print("weak scaling: no np 1 run, skipped", file=sys.stderr)
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    print("\n### Weak scaling (synthetic: per rank 4 query heads, 1 KV head, 1024 MLP features, "
          "8192 vocabulary rows; hidden 1024, 16 layers)\n")
    print("Streamed = the weights a decode step reads on each rank (constant by design); resident adds the "
          "replicated embedding, which grows with the rank count, as do the logits allgather and the argmax.\n")
    print("| ranks | streamed MB per rank | resident MB per rank | decode ms/token, best | in collectives | efficiency, best (median) | prefill ms/token, best | efficiency, best (median) |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    # Efficiency from the best repetitions (best over best) and from the
    # medians; the bars show the least-disturbed decode repetition.
    eff = {}
    for ph in ("decode", "prefill"):
        t = {n: [r["wall_s"] / r["tokens"] for r in select(syn, np=n, phase=ph)] for n in nps}
        eff[ph] = [(min(t[1]) / min(t[n]), med(t[1]) / med(t[n])) for n in nps]
    ax = axes[0]
    comp, coll = [], []
    for n in nps:
        r = min(select(syn, np=n, phase="decode"), key=lambda r: r["wall_s"])
        comp.append((np.mean(r["rank_s"]) - r["allreduce_s_mean"] - r["allgather_s_mean"]) / r["tokens"] * 1e3)
        coll.append((r["allreduce_s_mean"] + r["allgather_s_mean"]) / r["tokens"] * 1e3)
    xs = [str(n) for n in nps]
    ax.bar(xs, comp, color=S1, width=0.62, edgecolor=SURFACE, linewidth=1.5, label="compute", zorder=3)
    ax.bar(xs, coll, bottom=comp, color=S2, width=0.62, edgecolor=SURFACE, linewidth=1.5,
           label="in collectives (incl. waiting)", zorder=3)
    for x, a, b in zip(xs, comp, coll):
        ax.text(x, a + b, f"{a + b:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_title("decode: ms per token (least-disturbed repetition)")
    ax.set_xlabel("ranks (1 thread each)")
    ax.set_ylabel("ms per token (mean over ranks)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, (np.array(comp) + np.array(coll)).max() * 1.2)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
    for ph, c, mk in (("decode", S1, "o"), ("prefill", S2, "s")):
        ax.plot(nps, [e[0] for e in eff[ph]], color=c, marker=mk, label=ph, markeredgecolor=SURFACE,
                markeredgewidth=1, zorder=3)
        ax.plot(nps, [e[1] for e in eff[ph]], color=c, marker=mk, lw=1, ls=(0, (2, 2)), markerfacecolor=SURFACE,
                markeredgecolor=c, markeredgewidth=1.2, zorder=3)
    ax.text(0.98, 0.95, "filled: best repetitions\nhollow: medians", transform=ax.transAxes, fontsize=8,
            color=INK2, ha="right", va="top")
    ax.set_xticks(nps)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("ranks (1 thread each)")
    ax.set_ylabel("weak-scaling efficiency  t(1) / t(p)")
    ax.set_title("efficiency (1.0 = every rank as fast as one alone)")
    ax.legend(loc="lower left", fontsize=8)
    fig.suptitle("Weak scaling: model width grows with the rank count (synthetic weights)", x=0.06, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, "weak_scaling.svg")
    for i, n in enumerate(nps):
        rs = select(syn, np=n)
        d = select(rs, phase="decode")
        p = select(rs, phase="prefill")
        bd = min(d, key=lambda r: r["wall_s"])
        dt = bd["wall_s"] / bd["tokens"] * 1e3
        pt = min(r["wall_s"] / r["tokens"] for r in p) * 1e3
        share = (bd["allreduce_s_mean"] + bd["allgather_s_mean"]) / np.mean(bd["rank_s"])
        e_d, e_p = eff["decode"][i], eff["prefill"][i]
        print(f"| {n} | {rs[0].get('streamed_mb', float('nan')):.0f} | {rs[0]['shard_mb']:.0f} | {dt:.2f} | "
              f"{share:.0%} | {e_d[0]:.2f} ({e_d[1]:.2f}) | {pt:.3f} | {e_p[0]:.2f} ({e_p[1]:.2f}) |")


# ---------------------------------------------------------------------------
# Cluster model
# ---------------------------------------------------------------------------


def doubling_steps(p):
    """Steps of a recursive-doubling collective over p ranks."""
    lg = int(math.log2(p))
    return lg if 1 << lg == p else lg + 2


def token_comm_us(m, p, alpha_us, bw_gbs):
    """A decode token's communication: 2 allreduces of [1, hidden] f32 per
    layer, and the logits allgather, where each rank receives (p-1)/p of the
    vocabulary."""
    if p == 1:
        return 0.0
    return (2 * m["layers"] * allreduce_model(p, m["hidden"] * 4, alpha_us, bw_gbs)
            + doubling_steps(p) * alpha_us + m["vocab"] * 4 * (p - 1) / p / (bw_gbs * 1e3))


def allreduce_model(p, nbytes, alpha_us, bw_gbs):
    """Best of recursive doubling and ring, in us: the textbook alpha-beta
    costs. Recursive doubling (Thakur, Rabenseifner & Gropp 2005) takes
    log2 p steps for a power of two; otherwise the extra ranks fold into the
    nearest lower power of two first and get the result last, 2 more steps.
    Ring: Patarasuk & Yuan 2009."""
    if p == 1:
        return 0.0
    beta = 1.0 / (bw_gbs * 1e3)  # us per byte
    rd = doubling_steps(p) * (alpha_us + nbytes * beta)
    ring = 2 * (p - 1) * alpha_us + 2 * (p - 1) / p * nbytes * beta
    return min(rd, ring)


def kv_heads_of(a, b, group):
    """parallel.cpp's kv_heads_of: the KV heads query heads [a, b) read, or
    None when they do not all serve the same number of the range's heads."""
    first, last = a // group, (b - 1) // group
    if first != last:
        head_run, tail_run = (first + 1) * group - a, b - last * group
        uniform = head_run == tail_run if last == first + 1 else head_run == group and tail_run == group
        if not uniform:
            return None
    return first, last + 1


def plan(heads, kv, ffn, world):
    """plan_tensor_parallel, mirrored: [(q_heads, kv_heads, ffn_features)]
    per rank, or None where the planner throws."""
    group = heads // kv
    if world > heads:
        return None
    inf = (math.inf, math.inf, -1)
    best = [[inf] * (world + 1) for _ in range(heads + 1)]
    best[0][0] = (0, 0, 0)
    for k in range(1, world + 1):
        for i in range(k, heads + 1):
            for j in range(k - 1, i):
                prev = best[j][k - 1]
                if prev[2] < 0:
                    continue
                r = kv_heads_of(j, i, group)
                if r is None:
                    continue
                cost = (i - j) + (r[1] - r[0])
                cand = (max(prev[0], cost), prev[1] + cost, j)
                if best[i][k][2] < 0 or cand[:2] < best[i][k][:2]:
                    best[i][k] = cand
    if best[heads][world][2] < 0:
        return None
    granule = 32 if ffn % 32 == 0 else 1
    units = ffn // granule
    if units < world:
        return None
    out, end = [], heads
    for k in range(world, 0, -1):
        begin = best[end][k][2]
        r = kv_heads_of(begin, end, group)
        f = ((k * units // world) - ((k - 1) * units // world)) * granule
        out.append((end - begin, r[1] - r[0], f))
        end = begin
    return out[::-1]


def largest_share(m, world):
    """The largest rank's share of the weights a decode step streams, or None
    for a world size the planner rejects."""
    shards = plan(m["heads"], m["kv"], m["ffn"], world)
    if shards is None:
        return None
    h, d, L = m["hidden"], m["head_dim"], m["layers"]
    whole = L * (2 * m["heads"] * d * h + 2 * m["kv"] * d * h + 3 * m["ffn"] * h) + m["vocab"] * h
    vocab_rank = -(-m["vocab"] // world)
    biggest = max(L * (2 * q * d * h + 2 * kv * d * h + 3 * f * h) + vocab_rank * h for q, kv, f in shards)
    return biggest / whole


SMOLLM2 = dict(name="SmolLM2-135M", layers=30, hidden=576, heads=9, kv=3, head_dim=64, ffn=1536, vocab=49152)
# Llama-3-8B's shapes; its untied LM head is streamed, its embedding is not.
LLAMA8B = dict(name="Llama-3-8B shapes", layers=32, hidden=4096, heads=32, kv=8, head_dim=128, ffn=14336,
               vocab=128256)


def streamed_params(m):
    h, d = m["hidden"], m["head_dim"]
    return m["layers"] * (2 * m["heads"] * d * h + 2 * m["kv"] * d * h + 3 * m["ffn"] * h) + m["vocab"] * h


def cluster_model(rows, out):
    """Decode-step speedup of tensor parallelism over p nodes: the measured
    single-node decode time, split by the planner's actual shards (the
    largest rank sets the pace), plus an alpha-beta model of the network."""
    runs = strong_runs(rows)
    node = runs.get((True, 1, 4, "decode"))
    if not node:
        print("cluster model: no 4-thread single-process run, skipped", file=sys.stderr)
        return
    t_node_ms = 1e3 / max(node)  # one node = this laptop, 4 threads, one process, best repetition
    # Interconnect assumptions (stated in docs/distributed.md).
    nets = [("fast network: 2 us/step, 25 GB/s", 2.0, 25.0, S1),
            ("slow network: 10 us/step, 10 GB/s", 10.0, 10.0, S2)]
    scale = streamed_params(LLAMA8B) / streamed_params(SMOLLM2)
    models = [(SMOLLM2, t_node_ms, [1, 2, 3, 4, 5, 6, 7, 8, 9]),
              (LLAMA8B, t_node_ms * scale, [1, 2, 4, 8, 16, 32])]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    print("\n### Cluster model: decode speedup over one node (each node = this laptop at 4 threads)\n")
    print(f"One node, SmolLM2-135M: {t_node_ms:.2f} ms per token (measured: 1 process x 4 threads, best repetition). "
          f"Llama-3-8B shapes: the same, scaled by the weights a decode step streams ({scale:.1f}x). "
          "Compute at p nodes = one node's time x the largest rank's share under the planner; "
          "SmolLM2 stops at 9 ranks, its query-head count.\n")
    for m, t1, ps in models:
        for nname, a, bw, c in nets:
            cells = []
            for p in ps:
                share = largest_share(m, p)
                comm_us = token_comm_us(m, p, a, bw)
                t = t1 * share + comm_us / 1e3
                cells.append((p, t1 / t, comm_us / 1e3 / t, share))
            c_ = "; ".join(f"p={p}: {sp:.1f}x ({cs:.0%} comm)" for p, sp, cs, _ in cells[1:])
            print(f"- {m['name']}, {nname}: {c_}")
        shares = "; ".join(f"p={p}: {largest_share(m, p):.3f} (ideal {1 / p:.3f})" for p in ps[1:])
        print(f"- {m['name']}, largest rank's share of the streamed weights: {shares}")
    for ax, (m, t1, ps) in zip(axes, models):
        ax.plot(ps, ps, color=INK2, lw=1, ls=(0, (4, 3)))
        for nname, a, bw, c in nets:
            sp = []
            for p in ps:
                comm_us = token_comm_us(m, p, a, bw)
                sp.append(t1 / (t1 * largest_share(m, p) + comm_us / 1e3))
            ax.plot(ps, sp, color=c, marker="o", label=nname, markeredgecolor=SURFACE, markeredgewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(ps)
        ax.set_xticklabels([str(p) for p in ps])
        ax.set_yticks([1, 2, 4, 8, 16, 32])
        ax.set_yticklabels(["1", "2", "4", "8", "16", "32"])
        ax.set_ylim(0.8, 40)
        ax.set_xlabel("nodes (one rank each)")
        ax.set_title(f"{m['name']}: {t1:.1f} ms/token on one node" if t1 < 100
                     else f"{m['name']}: {t1:.0f} ms/token on one node")
        ax.text(ps[-1] * 0.92, ps[-1] * 1.12, "ideal", color=INK2, fontsize=8, ha="right")
    axes[0].set_ylabel("decode speedup (model)")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Modelled, not measured: tensor-parallel decode across nodes (alpha-beta network model)",
                 x=0.06, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, "cluster_model.svg")


def pmpi(rows):
    prof = select(rows, mode="pmpi")
    if not prof:
        return
    print("\n### PMPI profile (independent of the engine's own counters)\n")
    print("Per rank, over the warmup and the timed repetitions. The 8-byte MPI_Allreduce is the bench's own "
          "(the idle-barrier measurement); MPI_Barrier rows are the bench's too.\n")
    print("| ranks | call | message bucket | calls per rank | bytes per rank | bytes per call | seconds per rank (min / mean / max) | us per call (mean) |")
    print("|---:|---|---:|---:|---:|---:|---|---:|")
    for r in prof:
        if r["call"] == "MPI_Barrier":
            continue
        print(f"| {r['np']} | {r['call']} | {r['bucket_bytes']} B | {r['calls']:.0f} | {r['bytes']:.0f} | "
              f"{r['bytes'] / r['calls']:.0f} | {r['s_min']:.4f} / {r['s_mean']:.4f} / {r['s_max']:.4f} | "
              f"{r['s_mean'] / r['calls'] * 1e6:.1f} |")
    for src, n in sorted({(r["_src"], r["np"]) for r in prof}):
        counted = select(rows, mode="model", label="pmpi", np=n, _src=src)
        if counted:
            reps = len({r["rep"] for r in counted})
            calls = sum(r["allreduce_calls"] for r in counted)
            print(f"\n{src.split('/')[-1]}, {n} ranks: the engine's own counters saw {calls:.0f} allreduce calls "
                  f"over the {reps} timed repetitions, {calls / reps:.0f} per repetition "
                  "(128-token prefill + 64 decode steps).", end="")
    print()


# ---------------------------------------------------------------------------
# Pipeline parallelism and TP x PP (docs/pipeline.md)
# ---------------------------------------------------------------------------

GRID_ORDER = [(1, 1), (2, 1), (1, 2), (4, 1), (2, 2), (1, 4), (4, 2), (2, 4), (1, 8)]


def grid_rows(rows, prefix, **kw):
    return [r for r in rows if r.get("mode") == "model" and "pp" in r
            and r["label"].startswith(prefix) and all(r.get(k) == v for k, v in kw.items())]


def comm_parts(r, i):
    """Rank i's seconds in each kind of communication, and the rest (compute)."""
    send, recv = r["send_s"][i], r["recv_s"][i]
    bcast = r["pp_broadcast_s"][i]
    ar, ag = r["allreduce_s"][i], r["allgather_s"][i]
    compute = r["rank_s"][i] - send - recv - bcast - ar - ag
    return {"compute": compute, "send": send, "recv": recv, "logits bcast": bcast,
            "allreduce": ar, "allgather": ag}


def best(rs):
    return max(rs, key=lambda r: r["tok_s"])


def idle_fraction(r):
    """Share of rank-time not computing, averaged over ranks: in a prefill,
    the pipeline bubble plus every other wait and transfer."""
    wall = r["wall_s"]
    return 1.0 - sum(comm_parts(r, i)["compute"] for i in range(r["np"])) / (r["np"] * wall)


def pipeline_grids(rows, out):
    rs = grid_rows(rows, "pp-round", microbatches=1, logits="broadcast")
    if not rs:
        return
    print("\n### Pipeline grids (bf16, 1 thread per rank, 128-token prefill + 64 decode)\n")
    print("| grid TP x PP | ranks | decode tok/s best (median) | prefill tok/s best (median) "
          "| weights MB per rank (max) | KV MB per rank |")
    print("| --- | --- | --- | --- | --- | --- |")
    base = {}
    table = {}
    for tp, pp in GRID_ORDER:
        g = [r for r in rs if r["tp"] == tp and r["pp"] == pp]
        if not g:
            print(f"| {tp} x {pp} | {tp*pp} | not run | | | |")
            continue
        d = [r for r in g if r["phase"] == "decode"]
        f = [r for r in g if r["phase"] == "prefill"]
        table[(tp, pp)] = (best(d), best(f), d, f)
        if (tp, pp) == (1, 1):
            base = {"decode": best(d)["tok_s"], "prefill": best(f)["tok_s"]}
        print(f"| {tp} x {pp} | {tp*pp} | {best(d)['tok_s']:.0f} ({med([r['tok_s'] for r in d]):.0f}) "
              f"| {best(f)['tok_s']:.0f} ({med([r['tok_s'] for r in f]):.0f}) "
              f"| {best(d)['weights_mb_max']:.0f} | {best(d)['kv_mb']:.2f} |")
    if base:
        print("\nSpeedup of the best run over the best 1 x 1:")
        for k, (d, f, _, _) in table.items():
            print(f"  {k[0]} x {k[1]}: decode {d['tok_s']/base['decode']:.2f}x, "
                  f"prefill {f['tok_s']/base['prefill']:.2f}x")

    # Per-token decode breakdown for the pure and mixed pipelines, best run.
    print("\n### Decode breakdown, best run, ms per token, per rank "
          "(recv and stage 0..S-2's logits bcast include waiting)\n")
    kinds = ["compute", "send", "recv", "logits bcast", "allreduce", "allgather"]
    print("| grid | rank (stage, tp) | " + " | ".join(kinds) + " |")
    print("| --- | --- |" + " --- |" * len(kinds))
    for key in [(1, 2), (1, 4), (2, 2), (1, 8)]:
        if key not in table:
            continue
        d = table[key][0]
        for i in range(d["np"]):
            p = comm_parts(d, i)
            print(f"| {key[0]} x {key[1]} | {i} ({i // key[0]}, {i % key[0]}) | " +
                  " | ".join(f"{1e3 * p[k] / d['tokens']:.3f}" for k in kinds) + " |")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    labels = [f"{tp}x{pp}" for tp, pp in GRID_ORDER if (tp, pp) in table]
    x = np.arange(len(labels))
    for ax, ph, idx, title in [(axes[0], "decode", 0, "Decode, tok/s (best)"),
                               (axes[1], "prefill", 1, "Prefill (128 tokens), tok/s (best)")]:
        vals = [table[k][idx]["tok_s"] for k in GRID_ORDER if k in table]
        colours = [S1 if k[1] == 1 else (S2 if k[0] == 1 else S3) for k in GRID_ORDER if k in table]
        ax.bar(x, vals, color=colours)
        ax.set_xticks(x, labels)
        ax.set_xlabel("grid, TP x PP")
        ax.set_title(title)
        if base:
            ax.axhline(base[ph], color=INK2, linewidth=0.8, linestyle="--")
    axes[0].legend(handles=[matplotlib.patches.Patch(color=S1, label="TP only"),
                            matplotlib.patches.Patch(color=S2, label="PP only"),
                            matplotlib.patches.Patch(color=S3, label="TP x PP")], loc="upper right")
    save(fig, out, "pp_grids.svg")

    # Stacked decode breakdown of the slowest... every rank of 1x4.
    if (1, 4) in table:
        d = table[(1, 4)][0]
        fig, ax = plt.subplots(figsize=(5, 3))
        bottom = np.zeros(d["np"])
        for k, c in zip(["compute", "recv", "logits bcast", "send"], [S1, S2, S3, S4]):
            v = np.array([1e3 * comm_parts(d, i)[k] / d["tokens"] for i in range(d["np"])])
            ax.bar(np.arange(d["np"]), v, bottom=bottom, color=c, label=k)
            bottom += v
        ax.set_xticks(np.arange(d["np"]), [f"stage {i}" for i in range(d["np"])])
        ax.set_ylabel("ms per token")
        ax.set_title("1 x 4 decode: each stage computes a quarter, waits the rest")
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        save(fig, out, "pp_decode_breakdown.svg")


def pipeline_micro(rows, out):
    rs = grid_rows(rows, "mb-round", phase="prefill", logits="broadcast")
    if not rs:
        return
    print("\n### Prefill micro-batches (best of runs)\n")
    print("| grid | prompt | M | prefill tok/s | idle share (measured) | GPipe bubble (S-1)/(M+S-1) |")
    print("| --- | --- | --- | --- | --- | --- |")
    series = collections.defaultdict(list)
    baselines = {}
    for p in sorted({r["prompt_tokens"] if "prompt_tokens" in r else r["tokens"] for r in rs}):
        for tp, pp in [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (1, 4), (1, 8)]:
            for m in [1, 2, 4, 8, 16]:
                g = [r for r in rs if r["tp"] == tp and r["pp"] == pp and r["microbatches"] == m
                     and r["tokens"] == p]
                if not g:
                    continue
                b = best(g)
                theory = (pp - 1) / (m + pp - 1)
                print(f"| {tp} x {pp} | {p} | {m} | {b['tok_s']:.0f} | {idle_fraction(b):.2f} | {theory:.2f} |")
                if pp == 1:
                    baselines[(tp, p)] = b["tok_s"]
                else:
                    series[(tp, pp, p)].append((m, b["tok_s"]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for ax, p in zip(axes, [128, 512]):
        for (tp, pp, pr), c in zip([k for k in series if k[2] == p], [S1, S2, S3, S4]):
            ms, ts = zip(*series[(tp, pp, pr)])
            ax.plot(ms, ts, marker="o", color=c, label=f"{tp} x {pp}")
        for (tp, pr), v in baselines.items():
            if pr == p and tp in (1, 4):
                ax.axhline(v, color=INK2, linewidth=0.8, linestyle="--" if tp == 1 else ":")
                ax.annotate(f"{tp} x 1 (no pipeline)", (1, v), xytext=(2, 2),
                            textcoords="offset points", color=INK2, fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("micro-batches M")
        ax.set_title(f"Prefill of {p} tokens, tok/s (best)")
        ax.legend()
    save(fig, out, "pp_microbatches.svg")


def pipeline_logits(rows):
    rs = grid_rows(rows, "lg-round", phase="decode", microbatches=1)
    if not rs:
        return
    print("\n### Logits broadcast vs the last stage's argmax only (decode, best run)\n")
    print("| grid | broadcast tok/s | rank-0-only tok/s | gain | ms/token saved | last stage's bcast ms/token |")
    print("| --- | --- | --- | --- | --- | --- |")
    for tp, pp in [(1, 2), (2, 2), (1, 4), (1, 8)]:
        a = [r for r in rs if r["tp"] == tp and r["pp"] == pp and r["logits"] == "broadcast"]
        b = [r for r in rs if r["tp"] == tp and r["pp"] == pp and r["logits"] == "rank0"]
        if not a or not b:
            continue
        ba, bb = best(a), best(b)
        last = ba["np"] - 1
        print(f"| {tp} x {pp} | {ba['tok_s']:.1f} | {bb['tok_s']:.1f} | {bb['tok_s']/ba['tok_s']:.3f}x "
              f"| {1e3 * (1/ba['tok_s'] - 1/bb['tok_s']):.3f} "
              f"| {1e3 * ba['pp_broadcast_s'][last] / ba['tokens']:.3f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--png", action="store_true", help="also write PNG previews")
    a = ap.parse_args()
    global PREVIEW
    PREVIEW = a.png
    rows = load(a.results)
    loads = [r["load1"] for r in rows if "load1" in r]
    if loads:
        print(f"{len(rows)} records; 1-minute load average during runs: median {med(loads):.1f}, "
              f"max {max(loads):.1f}")
    strong_scaling(rows, a.out)
    formats(rows)
    breakdown(rows, a.out)
    allreduce_fig(rows, a.out)
    weak_scaling(rows, a.out)
    cluster_model(rows, a.out)
    pmpi(rows)
    overlap(rows)
    pipeline_grids(rows, a.out)
    pipeline_micro(rows, a.out)
    pipeline_logits(rows)


if __name__ == "__main__":
    main()
