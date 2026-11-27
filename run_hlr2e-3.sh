
#!/bin/bash

set -euo pipefail

# Run all four experiments sequentially.
# Stop immediately if any experiment fails.

LOG_DIR="logs/hlr2e-3"
mkdir -p "$LOG_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "Starting four experiments: HLR = 2e-3"
echo "Logs: $LOG_DIR"
echo "Started: $(date)"

run_experiment() {
    MODEL="$1"
    CONDITION="$2"

    echo ""
    echo "=========================================="
    echo "Starting: ${MODEL}__${CONDITION}"
    echo "Time: $(date)"
    echo "=========================================="

    uv run python -m src.experiments \
        --model "$MODEL" \
        --condition "$CONDITION" \
        --variant hlr2e-3 \
        2>&1 | tee "$LOG_DIR/${MODEL}__${CONDITION}_${TIMESTAMP}.log"

    echo "Completed: ${MODEL}__${CONDITION}"
}

# 1. mrrubino - base
run_experiment mrrubino base_full

# 2. mrrubino - continued pre-training
run_experiment mrrubino cpt_full

# 3. LV-60 - base
run_experiment lv60 base_full

# 4. LV-60 - continued pre-training
run_experiment lv60 cpt_full

echo ""
echo "=========================================="
echo "ALL FOUR EXPERIMENTS COMPLETED!"
echo "Finished: $(date)"
echo "=========================================="
