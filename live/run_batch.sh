#!/bin/bash
# Pre-registered live runs (PREREG_live.md): greedy, K=4, T=25, 600 gold items,
# tasks trec and banking77, n in {16, 64}, seeds 101-108. Runs sequentially against the
# local llama.cpp server on port 8081; a finished run (its JSON exists) is skipped, so the
# batch can be stopped and restarted. A failed run is retried once.
cd "$(dirname "$0")/code" || exit 1
PY=python
LOG=../results/batch.log
for task in trec banking77; do
  for n in 16 64; do
    for seed in 101 102 103 104 105 106 107 108; do
      out="live_${task}_greedy_n${n}_K4_s${seed}"
      if [ -f "../results/runs/${out}.json" ] && grep -q '"final_artifact"' "../results/runs/${out}.json"; then
        continue
      fi
      for attempt in 1 2; do
        start=$(date +%s)
        echo "$(date '+%F %T') START ${out} attempt ${attempt}" >> "$LOG"
        if $PY selfimprove.py --task "$task" --solver_url http://127.0.0.1:8081 \
            --proposer_url http://127.0.0.1:8081 --proposer_tag qwen2.5-1.5b-q8 --conc 16 \
            --n "$n" --K 4 --T 25 --rule greedy --n_gold 600 --seed "$seed" --out "$out" \
            >> "../results/${out}.log" 2>&1; then
          echo "$(date '+%F %T') DONE  ${out} in $(( $(date +%s) - start ))s" >> "$LOG"
          break
        fi
        echo "$(date '+%F %T') FAIL  ${out} attempt ${attempt}" >> "$LOG"
      done
    done
  done
done
echo "$(date '+%F %T') BATCH COMPLETE" >> "$LOG"
