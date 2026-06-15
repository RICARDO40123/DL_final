#!/usr/bin/env bash
# U_Net-LLM on BUSI: DeepSeek + LLaMA (100 epoch)
# Results -> /home/Final/results/

set -euo pipefail

cd /home/Final
RESULTS=/home/Final/results
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-100}
BATCH_SIZE=${BATCH_SIZE:-4}
DATASET=BUSI

mkdir -p "$RESULTS"

run_variant() {
  local LLM_MODE=$1
  local CKPT_DIR="${RESULTS}/U_Net-LLM-${LLM_MODE^}_${DATASET}"

  echo "=== Train: U_Net-LLM (${LLM_MODE}) x ${DATASET}, ${EPOCHS} epoch, batch=${BATCH_SIZE} ==="
  python experiments/train.py \
    --model U_Net-LLM \
    --dataset "$DATASET" \
    --llm_mode "$LLM_MODE" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --results_root "$RESULTS" \
    --gpu "$GPU"

  echo "=== Eval: U_Net-LLM (${LLM_MODE}) x ${DATASET} (test) ==="
  python experiments/eval.py \
    --model U_Net-LLM \
    --dataset "$DATASET" \
    --llm_mode "$LLM_MODE" \
    --ckpt "${CKPT_DIR}/best.pth" \
    --results_root "$RESULTS" \
    --split test \
    --gpu "$GPU"
}

run_variant deepseek
run_variant llama

python experiments/collect_results.py --results_root "$RESULTS"

echo "Done. Summary: ${RESULTS}/all_results.csv"
