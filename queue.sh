#!/bin/bash
cd /Users/abigailkok/Documents/Internship_Project
mkdir -p logs

# wait for the running cpt_full to finish
while kill -0 68387 2>/dev/null; do sleep 60; done
echo "cpt_full finished, queue starting $(date)" >> logs/queue.log

echo "=== lv60 base_head 2e-3 started $(date)" >> logs/queue.log
uv run python -m src.experiments --model lv60 --condition base_head \
  --ctc-lr-head 2e-3 --out-root models/experiments_hlr2e-3 \
  > logs/lv60_base_head_2e-3.log 2>&1
echo "=== finished, exit code $? at $(date)" >> logs/queue.log

echo "=== lv60 cpt_head 2e-3 started $(date)" >> logs/queue.log
uv run python -m src.experiments --model lv60 --condition cpt_head \
  --ssl-init models/experiments/lv60__cpt_head/ssl/step_1000 \
  --ctc-lr-head 2e-3 --out-root models/experiments_hlr2e-3 \
  > logs/lv60_cpt_head_2e-3.log 2>&1
echo "=== finished, exit code $? at $(date)" >> logs/queue.log
