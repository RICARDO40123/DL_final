#!/usr/bin/env bash
# Optional failure analysis for both Attn variants vs baseline
set -euo pipefail

cd /home/Final
RESULTS=/home/Final/results_improvement
BASELINE_CKPT=/home/Final/results/CMUNeXt-LLM-Deepseek_BUSI/best.pth
GPU=${GPU:-0}

for MODEL in CMUNeXt-LLM-AttnPost CMUNeXt-LLM-AttnPre; do
  CKPT="${RESULTS}/${MODEL}-Deepseek_BUSI/best.pth"
  echo "=== Failure analysis: ${MODEL} ==="
  MPLBACKEND=Agg python experiments/analyze_failures.py \
    --model "$MODEL" \
    --dataset BUSI \
    --llm_mode deepseek \
    --ckpt "$CKPT" \
    --compare_ckpt "$BASELINE_CKPT" \
    --compare_model CMUNeXt-LLM \
    --results_root "$RESULTS" \
    --robustness \
    --gpu "$GPU"
done

echo "Done."
