#!/bin/bash
# Paired A/B runner: one benchmark process at a time, (A,B) then (B,A) alternating.
S=/private/tmp/claude-501/s/550557063803/scratchpad/night
M=/Users/matias/orca/workspaces/LLMInferenceEngine/inference-spec-decoding/models/SmolLM2-135M
D=/Users/matias/orca/workspaces/LLMInferenceEngine/inference-perf-swarm/bench/results/night-2026-12-06/rigor
R=$D/raw; CSV=$D/paged.csv.tmp; CSV=$D/paired.csv; SKIP=$D/skips.log
STOP=$(date -j -f '%Y-%m-%d %H:%M' "$(date +%Y-%m-%d) 05:30" +%s)
cd /private/tmp
[ -f $CSV ] || echo "config,pair,order,a_label,b_label,a_value,b_value,unit,higher_is_better,ratio_new_over_base_speed,load1,timestamp" > $CSV
python3 -c "w=open('$S/longprompt.txt').read().split();print(' '.join(w[:1843]))" > $D/prompt2048.txt
PROMPT=$(cat $D/prompt2048.txt)
load1() { uptime | sed -E 's/.*load averages?: ([0-9.]+).*/\1/'; }
# cmd CONFIG VARIANT -> runs the trial command for variant (base|new for A/B; f32|bf16 for kv configs)
trial() {
  local c=$1 v=$2 log=$3 bin
  bin=$S/$v/build/release
  case $c in
    op_prefill_t1)  $bin/bench/minillm_bench --model-dir $M --filter prefill.attention --prompt-tokens 2048 --threads 1 --samples 5 --min-time-ms 400 ;;
    op_prefill_t10) $bin/bench/minillm_bench --model-dir $M --filter prefill.attention --prompt-tokens 2048 --threads 10 --samples 5 --min-time-ms 400 ;;
    op_decode_c1024_t1)  $bin/bench/minillm_bench --model-dir $M --filter decode.attention --prompt-tokens 960 --decode-tokens 64 --threads 1 --samples 5 --min-time-ms 400 ;;
    op_decode_c1024_t10) $bin/bench/minillm_bench --model-dir $M --filter decode.attention --prompt-tokens 960 --decode-tokens 64 --threads 10 --samples 5 --min-time-ms 400 ;;
    op_decode_c4096_t1)  $bin/bench/minillm_bench --model-dir $M --filter decode.attention --prompt-tokens 4032 --decode-tokens 64 --threads 1 --samples 5 --min-time-ms 400 ;;
    op_decode_c4096_t10) $bin/bench/minillm_bench --model-dir $M --filter decode.attention --prompt-tokens 4032 --decode-tokens 64 --threads 10 --samples 5 --min-time-ms 400 ;;
    model_p2048_t1) $bin/bench/minillm_bench --model-dir $M --filter model. --prompt-tokens 2048 --threads 1 --samples 3 ;;
    model_p2048_t4) $bin/bench/minillm_bench --model-dir $M --filter model. --prompt-tokens 2048 --threads 4 --samples 3 ;;
    model_p128_t4)  $bin/bench/minillm_bench --model-dir $M --filter model.decode --prompt-tokens 128 --decode-tokens 256 --threads 4 --samples 5 ;;
    paged_bs16_p1024_t4) $bin/bench/minillm_bench_paged --model-dir $M --threads 4 --block-sizes 16 --memory-block-sizes 16 --prompt-tokens 1024 --rounds 3 ;;
    cli_q8_0_t4) $S/new/build/release/src/minillm --model $M --prompt "$PROMPT" --max-tokens 256 --ignore-eos --threads 4 --weights q8_0 --kv-cache $v >/dev/null ;;
    cli_bf16_t4) $S/new/build/release/src/minillm --model $M --prompt "$PROMPT" --max-tokens 256 --ignore-eos --threads 4 --weights bf16 --kv-cache $v >/dev/null ;;
  esac >> $log 2>&1
}
# config -> metrics "kind:csvname" (model p2048 runs give two configs per process)
metrics() { case $1 in
  op_prefill*) echo op_prefill:$1;; op_decode*) echo op_decode:$1;;
  model_p2048_t1) echo "model_prefill:model_prefill_p2048_t1 model_decode:model_decode_p2048_t1";;
  model_p2048_t4) echo "model_prefill:model_prefill_p2048_t4 model_decode:model_decode_p2048_t4";;
  model_p128_t4) echo model_decode:model_decode_p128_t4_control;;
  paged*) echo paged:$1;; cli_q8_0_t4) echo cli:cli_kvbf16_vs_f32_wq8_0_t4_ctx2048;; cli_bf16_t4) echo cli:cli_kvbf16_vs_f32_wbf16_t4_ctx2048;;
esac; }
run_pair() { # config pairidx
  local c=$1 i=$2 A=base B=new
  case $c in cli*) A=f32; B=bf16;; esac
  local first=$A second=$B order=AB
  if [ $((i % 2)) -eq 0 ]; then first=$B; second=$A; order=BA; fi
  while :; do
    [ $(date +%s) -ge $STOP ] && return 1
    l=$(load1)
    if awk "BEGIN{exit !($l > 8)}"; then echo "$(date '+%F %T') skip $c pair $i load1=$l" >> $SKIP; sleep 60; continue; fi
    break
  done
  for v in $first $second; do
    log=$R/${c}_p${i}_${v}.log; : > $log
    { echo "## before $(date '+%F %T')"; uptime; } >> $log
    trial $c $v $log; echo "exit=$?" >> $log
    { echo "## after $(date '+%F %T')"; uptime; } >> $log
  done
  for m in $(metrics $c); do
    k=${m%%:*}; n=${m#*:}
    a=$(python3 $D/extract.py $k $R/${c}_p${i}_${A}.log); b=$(python3 $D/extract.py $k $R/${c}_p${i}_${B}.log)
    case $k in op_*) hib=0; u=us;; *) hib=1; u=tok/s;; esac
    r=$(python3 -c "a,b=$a,$b;print(f'{(b/a if $hib else a/b):.5f}')" 2>/dev/null || echo nan)
    echo "$n,$i,$order,$A,$B,$a,$b,$u,$hib,$r,$l,$(date '+%F %T')" >> $CSV
  done
  return 0
}
CONFIGS="op_prefill_t1 op_prefill_t10 op_decode_c1024_t1 op_decode_c1024_t10 op_decode_c4096_t1 op_decode_c4096_t10 model_p2048_t1 model_p2048_t4 model_p128_t4 paged_bs16_p1024_t4 cli_q8_0_t4 cli_bf16_t4"
for c in $CONFIGS; do for i in $(seq 1 16); do run_pair $c $i || break 2; done; done
# extra pairs round-robin while time allows
i=17
while [ $i -le 40 ]; do for c in $CONFIGS; do run_pair $c $i || { echo STOPPED > $D/DONE; exit 0; }; done; i=$((i+1)); done
echo DONE > $D/DONE
