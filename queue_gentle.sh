#!/bin/bash
cd /Users/abigailkok/Documents/Internship_Project
mkdir -p logs

run() {  # usage: run <logname> <args...>
  name=$1; shift
  echo "=== $name started $(date)" >> logs/queue_gentle.log
  uv run python -m src.experiments "$@" > "logs/$name.log" 2>&1
  echo "=== $name finished, exit code $? at $(date)" >> logs/queue_gentle.log
}

SSL="--condition cpt_head --ssl-steps 300 --eval-every 100 --ssl-lr 1e-5 --freeze-cnn --ssl-only --out-root models/experiments_gentle"
LV=models/experiments_gentle/lv60__cpt_head/ssl
MR=models/experiments_gentle/mrrubino__cpt_head/ssl
head() {  # usage: head <model> <ssl dir> <step>
  run gentle_$1_head_step$3 --model $1 --condition cpt_head --ssl-init $2/step_$3 \
    --ctc-lr-head 2e-3 --out-root models/gentle_ctc/step_$3
}

run gentle_lv60_ssl --model lv60 $SSL
head lv60 $LV 300
run gentle_mrrubino_ssl --model mrrubino $SSL
head mrrubino $MR 300
head lv60 $LV 100
head lv60 $LV 200
head mrrubino $MR 100
head mrrubino $MR 200
run mrrubino_base_head_2e-3 --model mrrubino --condition base_head \
  --ctc-lr-head 2e-3 --out-root models/experiments_hlr2e-3
