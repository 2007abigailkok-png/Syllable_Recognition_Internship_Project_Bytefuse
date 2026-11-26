#!/bin/bash
cd /Users/abigailkok/Documents/Internship_Project
mkdir -p logs

if pgrep -f "src.experiments|queue_full.sh|queue_gentle.sh" > /dev/null; then
  echo "Something is still running; wait for it to finish." >> logs/queue_final.log
  exit 1
fi

run() {  # usage: run <logname> <expected output dir> <args...>
  name=$1; outdir=$2; shift 2
  if [ -e "$outdir" ]; then
    echo "=== $name SKIPPED: $outdir already exists" >> logs/queue_final.log
    return
  fi
  echo "=== $name started $(date)" >> logs/queue_final.log
  uv run python -m src.experiments "$@" > "logs/final_$name.log" 2>&1
  echo "=== $name finished, exit code $? at $(date)" >> logs/queue_final.log
}

# --- main runs: cpt_full on the gentle step-300 checkpoint ---
for m in lv60 mrrubino; do
  run ${m}_cpt_full_gentle models/gentle_full/step_300/${m}__cpt_full \
    --model $m --condition cpt_full \
    --ssl-init models/experiments_gentle/${m}__cpt_head/ssl/step_300 \
    --out-root models/gentle_full/step_300
done

# --- optional 1: mrrubino aggressive cpt_head at head lr 2e-3 ---
run mrrubino_aggr_cpt_head_2e-3 models/experiments_hlr2e-3/mrrubino__cpt_head \
  --model mrrubino --condition cpt_head \
  --ssl-init models/experiments/mrrubino__cpt_head/ssl/step_1000 \
  --ctc-lr-head 2e-3 --out-root models/experiments_hlr2e-3

# --- optional 2: lv60 gentle SSL WITHOUT freezing the CNN ---
run lv60_ssl_nofreeze models/experiments_gentle_nofreeze/lv60__cpt_head \
  --model lv60 --condition cpt_head --ssl-steps 300 --eval-every 100 \
  --ssl-lr 1e-5 --ssl-only --out-root models/experiments_gentle_nofreeze
run lv60_head_nofreeze models/gentle_ctc_nofreeze/step_300/lv60__cpt_head \
  --model lv60 --condition cpt_head \
  --ssl-init models/experiments_gentle_nofreeze/lv60__cpt_head/ssl/step_300 \
  --ctc-lr-head 2e-3 --out-root models/gentle_ctc_nofreeze/step_300
