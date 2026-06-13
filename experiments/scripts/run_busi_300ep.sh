#!/usr/bin/env bash
# BUSI 补充复现：CMUNeXt / CMUNeXt+LLaMA，300 epoch（对齐 LLM4Seg 源码）
# 结果写入 results_300ep/，不覆盖 results/ 中的 100 epoch 主实验

set -euo pipefail
cd /home/Final

RESULTS_ROOT="/home/Final/results_300ep"
EPOCHS=300
DATASET="BUSI"
GPU=0
LLM_LAYER=14

echo "=== BUSI 300 epoch 补充复现（结果目录: ${RESULTS_ROOT}）==="

# 1. CMUNeXt baseline
echo "=== [1/2] CMUNeXt × BUSI, ${EPOCHS} epoch ==="
python experiments/train.py --model CMUNeXt --dataset "$DATASET" \
  --epochs "$EPOCHS" --results_root "$RESULTS_ROOT" --gpu "$GPU"
python experiments/eval.py --model CMUNeXt --dataset "$DATASET" \
  --ckpt "${RESULTS_ROOT}/CMUNeXt_${DATASET}/best.pth" \
  --results_root "$RESULTS_ROOT" --split test --gpu "$GPU"

# 2. CMUNeXt + LLaMA
echo "=== [2/2] CMUNeXt-LLM (LLaMA) × BUSI, ${EPOCHS} epoch ==="
python experiments/train.py --model CMUNeXt-LLM --dataset "$DATASET" \
  --llm_mode llama --llm_layer "$LLM_LAYER" \
  --epochs "$EPOCHS" --results_root "$RESULTS_ROOT" --gpu "$GPU"
python experiments/eval.py --model CMUNeXt-LLM --dataset "$DATASET" \
  --llm_mode llama --llm_layer "$LLM_LAYER" \
  --ckpt "${RESULTS_ROOT}/CMUNeXt-LLM-Llama_${DATASET}/best.pth" \
  --results_root "$RESULTS_ROOT" --split test --gpu "$GPU"

echo "=== 汇总 300 epoch 结果 ==="
python experiments/collect_results.py --results_root "$RESULTS_ROOT"

echo "=== 完成。100 epoch 主结果仍在 results/，未改动 ==="
