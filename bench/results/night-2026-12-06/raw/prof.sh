#!/bin/bash
N=/private/tmp/claude-501/s/550557063803/scratchpad/night
M=/Users/matias/orca/workspaces/LLMInferenceEngine/inference-spec-decoding/models/SmolLM2-135M
R=/Users/matias/orca/workspaces/LLMInferenceEngine/inference-perf-swarm/bench/results/night-2026-12-06/raw
cd /private/tmp
load() { { echo "## $1 $(date '+%F %T')"; uptime; ps -Ao pid,pcpu,comm -r | head -8; } >> $2; }
W=$(python3 -c "w=open('$N/longprompt.txt').read().split();print(' '.join(w[:1680]))")
for r in 1 2; do
 for t in base new; do
  f=$R/prof_decode_${t}_r${r}
  load before $f.load.log
  out=$N/prof_out_$t.txt; : > $out
  $N/$t/build/release/src/minillm --model $M --prompt "$W" --max-tokens 400 --ignore-eos --threads 4 --print-ids > $out 2> $f.stderr.log &
  pid=$!
  while [ ! -s $out ] && kill -0 $pid 2>/dev/null; do sleep 0.05; done
  sample $pid 6 1 -mayDie -file $f.sample.txt >/dev/null 2>&1
  wait $pid
  load after $f.load.log
  f=$R/prof_prefill1024_${t}_r${r}
  load before $f.load.log
  $N/$t/build/release/bench/minillm_bench --model-dir $M --filter model.prefill --prompt-tokens 1024 --threads 4 --samples 12 > $f.bench.log 2>&1 &
  pid=$!
  sleep 3
  sample $pid 8 1 -mayDie -file $f.sample.txt >/dev/null 2>&1
  wait $pid
  load after $f.load.log
 done
done
echo PROFDONE > $R/PROFDONE
