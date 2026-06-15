#!/usr/bin/env bash
# BUSI improvement: CMUNeXt + DeepSeek + EMCAD (Post-LLM and Pre-LLM)
# Results -> /home/Final/results_improvement/ (does not touch results/)

set -euo pipefail

cd /home/Final
RESULTS=/home/Final/results_improvement
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-100}
DATASET=BUSI
LLM_MODE=deepseek

mkdir -p "$RESULTS"

run_variant() {
  local MODEL=$1
  local CKPT_DIR="${RESULTS}/${MODEL}-${LLM_MODE^}_${DATASET}"
  # bash ${VAR^} only capitalizes first char; Deepseek dir uses Deepseek
  case "$MODEL" in
    CMUNeXt-LLM-AttnPost) CKPT_DIR="${RESULTS}/CMUNeXt-LLM-AttnPost-Deepseek_${DATASET}" ;;
    CMUNeXt-LLM-AttnPre)  CKPT_DIR="${RESULTS}/CMUNeXt-LLM-AttnPre-Deepseek_${DATASET}" ;;
  esac

  echo "=== Train: ${MODEL} x ${DATASET}, ${EPOCHS} epoch ==="
  python experiments/train.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --llm_mode "$LLM_MODE" \
    --epochs "$EPOCHS" \
    --results_root "$RESULTS" \
    --gpu "$GPU"

  echo "=== Eval: ${MODEL} x ${DATASET} (test) ==="
  python experiments/eval.py \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --llm_mode "$LLM_MODE" \
    --ckpt "${CKPT_DIR}/best.pth" \
    --results_root "$RESULTS" \
    --split test \
    --gpu "$GPU"
}

run_variant CMUNeXt-LLM-AttnPost
run_variant CMUNeXt-LLM-AttnPre

python experiments/collect_results.py --results_root "$RESULTS"

echo "Done. Summary: ${RESULTS}/all_results.csv"
