#!/usr/bin/env bash
# The tensor-parallel performance study behind docs/distributed.md.
#
#   cmake --preset mpi && cmake --build --preset mpi
#   bench/mpi/run_study.sh [out.jsonl]          # from the repo root
#   python3 bench/mpi/plot.py out.jsonl         # figures + tables
#
# Every measurement is one mpirun invocation of minillm_mpi_bench; its
# MPIBENCH lines (minus the prefix) are appended to the output file, one
# JSON object per line. Within a section, configurations are interleaved
# round by round (round 1: every configuration once; round 2: again; ...)
# so that a change in background load hits every configuration alike
# instead of one. Every comparison drawn from the results is within one
# section: a section that needs a baseline measures its own.
#
# This machine is shared: every run is `nice -n 15`, and the script refuses
# to start a run outside 08:00-21:30 local time (other jobs own the machine
# overnight). It stops, keeping what it has, if the window closes mid-study.
#
# Environment:
#   ROUNDS=3        rounds per section
#   SECTIONS="allreduce strong sync weak formats pmpi overlap"   which, in order
#            (the pipeline study, docs/pipeline.md: "pp_grid pp_micro pp_micro_base pp_logits")
#   MAX_NP=8        largest rank count tried
#
# Written for bash 3.2, the one macOS ships.

set -euo pipefail
cd "$(dirname "$0")/../.."

BENCH=build/mpi/bench/minillm_mpi_bench
PMPI_BENCH=build/mpi/bench/minillm_mpi_bench_pmpi
OUT=${1:-bench/results/mpi-$(date +%Y%m%d-%H%M).jsonl}
LOG=${OUT%.jsonl}.log
ROUNDS=${ROUNDS:-3}
SECTIONS=${SECTIONS:-"allreduce strong sync weak formats pmpi overlap"}
MAX_NP=${MAX_NP:-8}
MPIRUN=${MPIRUN:-mpirun}

[[ -x $BENCH ]] || { echo "run_study.sh: build the mpi preset first ($BENCH is missing)" >&2; exit 2; }
mkdir -p "$(dirname "$OUT")"

in_window() {
  local hm
  hm=$(date +%H%M)
  [[ $((10#$hm)) -ge 800 && $((10#$hm)) -lt 2130 ]]
}

# run <np> <args...>: one invocation, appended to $OUT.
run() {
  local np=$1
  shift
  if ! in_window; then
    echo "run_study.sh: outside 08:00-21:30, stopping; results so far are in $OUT" >&2
    exit 3
  fi
  [[ $np -le $MAX_NP ]] || return 0
  printf '%s np=%s %s (load %s)\n' "$(date +%H:%M:%S)" "$np" "$*" "$(sysctl -n vm.loadavg)" | tee -a "$LOG" >&2
  # A failed run is logged and skipped, not fatal: the study goes on.
  if ! nice -n 15 "$MPIRUN" --oversubscribe -np "$np" "$@" 2>>"$LOG" |
    sed -n 's/^MPIBENCH //p; s/^MPIPROF \(.*\)}$/\1,"mode":"pmpi"}/p' >>"$OUT"; then
    echo "run_study.sh: FAILED: np=$np $* (see $LOG)" | tee -a "$LOG" >&2
  fi
}

section_allreduce() {
  # The alpha-beta fit and the roofline: 4 B .. 64 MiB at 2, 4 and 8 ranks.
  local r np
  for r in $(seq "$ROUNDS"); do
    for np in 2 4 8; do run "$np" "$BENCH" --mode allreduce --reps 5 --label "round$r"; done
  done
}

section_strong() {
  # SmolLM2-135M, bf16: pure MPI (1 thread per rank), threads alone, and
  # hybrid, plus np 1 with no communicator at all (the overhead baseline).
  local r
  for r in $(seq "$ROUNDS"); do
    run 1 "$BENCH" --mode model --plain --threads 1 --label "round$r"
    run 1 "$BENCH" --mode model --threads 1 --label "round$r"
    run 2 "$BENCH" --mode model --threads 1 --label "round$r"
    run 3 "$BENCH" --mode model --threads 1 --label "round$r"
    run 4 "$BENCH" --mode model --threads 1 --label "round$r"
    run 8 "$BENCH" --mode model --threads 1 --label "round$r"
    run 1 "$BENCH" --mode model --plain --threads 2 --label "round$r"
    run 1 "$BENCH" --mode model --plain --threads 4 --label "round$r"
    run 2 "$BENCH" --mode model --threads 2 --label "round$r"
  done
}

section_sync() {
  # The breakdown: a barrier before each collective splits wait from
  # transfer; the no-MPI baseline is measured in the same rounds.
  local r np
  for r in $(seq "$ROUNDS"); do
    run 1 "$BENCH" --mode model --plain --threads 1 --label "sync-round$r"
    for np in 2 3 4 8; do run "$np" "$BENCH" --mode model --threads 1 --sync-timing --label "sync-round$r"; done
  done
}

section_weak() {
  # Per-rank shard constant: 4 query heads, 1 KV head, 1024 MLP features,
  # 8192 vocabulary rows, hidden 1024, 16 layers per rank count.
  local r np
  for r in $(seq "$ROUNDS"); do
    for np in 1 2 4 8; do run "$np" "$BENCH" --mode synthetic --threads 1 --label "round$r"; done
  done
}

section_formats() {
  local r np w
  for r in $(seq "$ROUNDS"); do
    for w in f32 bf16 q8_0; do
      for np in 1 2 4; do run "$np" "$BENCH" --mode model --weights "$w" --threads 1 --label "fmt-round$r"; done
    done
  done
}

section_pmpi() {
  # The same strong-scaling runs through the PMPI layer: an independent
  # account of calls, bytes and time per message size.
  local np
  [[ -x $PMPI_BENCH ]] || return 0
  for np in 2 4; do run "$np" "$PMPI_BENCH" --mode model --threads 1 --reps 3 --label pmpi; done
}

section_overlap() {
  # --overlap K: o_proj and down_proj in K chunks, each chunk's
  # MPI_Iallreduce started as soon as it is computed. K 1 is the blocking
  # baseline, measured in the same rounds. Even rounds run K in reverse, so
  # that no K always follows the same configuration.
  local r np k ks
  for r in $(seq "$ROUNDS"); do
    ks="1 2 4 8"
    [[ $((r % 2)) -eq 0 ]] && ks="8 4 2 1"
    for np in 2 4 8; do
      for k in $ks; do run "$np" "$BENCH" --mode model --threads 1 --overlap "$k" --label "ovl-round$r"; done
    done
  done
}

# grid <np> <pp> <args...>: one TP x PP run (np / pp TP ranks per stage).
grid() {
  local np=$1 pp=$2
  shift 2
  run "$np" "$BENCH" --mode model --threads 1 --grid --pp "$pp" "$@"
}

GRIDS="1:1 2:1 2:2 4:1 4:2 4:4 8:2 8:4 8:8"  # np:pp -> 1x1 2x1 1x2 4x1 2x2 1x4 4x2 2x4 1x8

section_pp_grid() {
  # Every grid, decode and prefill (128 + 64 tokens), no micro-batches.
  # Odd rounds walk the grids forwards, even rounds backwards.
  local r g gs
  for r in $(seq "$ROUNDS"); do
    gs=$GRIDS
    [[ $((r % 2)) -eq 0 ]] && gs=$(echo "$GRIDS" | tr ' ' '\n' | tail -r | tr '\n' ' ')
    for g in $gs; do grid "${g%:*}" "${g#*:}" --label "pp-round$r"; done
  done
}

section_pp_micro() {
  # Prefill micro-batches M on the pipelined grids, 128- and 512-token
  # prompts (8 decode tokens: the decode is not what this section measures).
  local r g m p
  for r in $(seq "$ROUNDS"); do
    for p in 128 512; do
      for g in 2:2 4:4 4:2 8:8; do
        for m in 1 2 4 8 16; do
          grid "${g%:*}" "${g#*:}" --microbatches "$m" --prompt-tokens "$p" --decode-tokens 8 \
            --label "mb-round$r"
        done
      done
    done
  done
}

section_pp_micro_base() {
  # pp_micro's baselines: no pipeline, the same prompts and decode length.
  local r g p
  for r in $(seq "$ROUNDS"); do
    for p in 128 512; do
      for g in 1:1 2:1 4:1; do
        grid "${g%:*}" "${g#*:}" --prompt-tokens "$p" --decode-tokens 8 --label "mb-round$r"
      done
    done
  done
}

section_pp_logits() {
  # The logits broadcast against the last stage's argmax alone, same rounds.
  local r g
  for r in $(seq "$ROUNDS"); do
    for g in 2:2 4:4 4:2 8:8; do
      grid "${g%:*}" "${g#*:}" --label "lg-round$r"
      grid "${g%:*}" "${g#*:}" --logits-rank0 --label "lg-round$r"
    done
  done
}

echo "run_study.sh: writing $OUT (log $LOG), sections: $SECTIONS, $ROUNDS rounds" >&2
{
  echo "# $(date) $(uname -m) $(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)"
  "$MPIRUN" --version | head -n 1
  git rev-parse --short HEAD
} >>"$LOG"
for s in $SECTIONS; do
  "section_$s"
done
echo "run_study.sh: done, $(grep -c . "$OUT") lines in $OUT" >&2
