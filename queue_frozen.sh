#!/bin/bash
cd /Users/abigailkok/Documents/Internship_Project
mkdir -p logs
LOG=logs/queue_frozen.log

if pgrep -f "src.experiments|queue_final.sh|queue_full.sh|queue_gentle.sh" > /dev/null; then
  echo "Something is still running; wait for it to finish. $(date)" >> $LOG
  exit 1
fi

run() {  # usage: run <logname> <expected output dir> <args...>
  name=$1; outdir=$2; shift 2
  if [ -e "$outdir" ]; then
    echo "=== $name SKIPPED: $outdir already exists" >> $LOG
    return
  fi
  echo "=== $name started $(date)" >> $LOG
  uv run python -m src.experiments "$@" > "logs/frozen_$name.log" 2>&1
  echo "=== $name finished, exit code $? at $(date)" >> $LOG
}

# --- cpt_full on the frozen-CNN SSL step-300 checkpoint (default CTC recipe, same as base_full) ---
for m in lv60 mrrubino; do
  SSL=models/experiments_gentle/${m}__cpt_head/ssl/step_300
  if [ ! -d "$SSL" ]; then
    echo "=== ${m}_cpt_full_frozen SKIPPED: missing $SSL" >> $LOG
    continue
  fi
  run ${m}_cpt_full_frozen models/gentle_full/step_300/${m}__cpt_full \
    --model $m --condition cpt_full --ssl-init $SSL --freeze-cnn \
    --out-root models/gentle_full/step_300
done

# --- mrrubino cpt_head on the same checkpoint (head lr 2e-3, as for the other head-only cells) ---
SSL=models/experiments_gentle/mrrubino__cpt_head/ssl/step_300
if [ -d "$SSL" ]; then
  run mrrubino_cpt_head_frozen models/gentle_ctc/step_300/mrrubino__cpt_head \
    --model mrrubino --condition cpt_head --ssl-init $SSL --freeze-cnn \
    --ctc-lr-head 2e-3 --out-root models/gentle_ctc/step_300
else
  echo "=== mrrubino_cpt_head_frozen SKIPPED: missing $SSL" >> $LOG
fi
