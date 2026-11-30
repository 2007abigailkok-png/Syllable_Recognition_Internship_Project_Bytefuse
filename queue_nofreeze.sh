#!/bin/bash
cd /Users/abigailkok/Documents/Internship_Project
mkdir -p logs
LOG=logs/queue_nofreeze.log

if pgrep -f "src.experiments|queue_final.sh|queue_full.sh|queue_gentle.sh|queue_frozen.sh" > /dev/null; then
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
  uv run python -m src.experiments "$@" > "logs/nofreeze_$name.log" 2>&1
  echo "=== $name finished, exit code $? at $(date)" >> $LOG
}

SSLROOT=models/experiments_gentle_nofreeze

# --- step 1: SSL without freezing the CNN (300 steps, lr 1e-5), once per model ---
for m in lv60 mrrubino; do
  if [ -d "$SSLROOT/${m}__cpt_head/ssl/step_300" ]; then
    echo "=== ${m}_ssl_nofreeze SKIPPED: step_300 already exists" >> $LOG
    continue
  fi
  run ${m}_ssl_nofreeze "$SSLROOT/${m}__cpt_head" \
    --model $m --condition cpt_head --ssl-steps 300 --eval-every 100 \
    --ssl-lr 1e-5 --ssl-only --out-root $SSLROOT
done

# --- step 2: mrrubino cpt_head (head lr 2e-3, like the other head-only cells) ---
SSL=$SSLROOT/mrrubino__cpt_head/ssl/step_300
if [ -d "$SSL" ]; then
  run mrrubino_cpt_head_nofreeze models/gentle_ctc_nofreeze/step_300/mrrubino__cpt_head \
    --model mrrubino --condition cpt_head --ssl-init $SSL \
    --ctc-lr-head 2e-3 --out-root models/gentle_ctc_nofreeze/step_300
else
  echo "=== mrrubino_cpt_head_nofreeze SKIPPED: missing $SSL" >> $LOG
fi

# --- step 3: cpt_full for both models (default CTC recipe, same as base_full) ---
for m in mrrubino lv60; do
  SSL=$SSLROOT/${m}__cpt_head/ssl/step_300
  if [ ! -d "$SSL" ]; then
    echo "=== ${m}_cpt_full_nofreeze SKIPPED: missing $SSL" >> $LOG
    continue
  fi
  run ${m}_cpt_full_nofreeze models/gentle_full_nofreeze/step_300/${m}__cpt_full \
    --model $m --condition cpt_full --ssl-init $SSL \
    --out-root models/gentle_full_nofreeze/step_300
done
