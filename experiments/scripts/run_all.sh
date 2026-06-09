#!/bin/bash
# 批量训练 + 评估（3 数据集 × 5 模型 + 2 LLM）
set -e
cd /home/Final
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate llm4seg

DATASETS="BUSI KvasirSEG tnscui"
EPOCHS=100
GPU=${GPU:-0}

for DS in $DATASETS; do
  for MODEL in U_Net UNetpp TransUnet CMUNeXt; do
    python experiments/train.py --model $MODEL --dataset $DS --epochs $EPOCHS --gpu $GPU
    python experiments/eval.py --model $MODEL --dataset $DS \
      --ckpt results/${MODEL}_${DS}/best.pth --split test --gpu $GPU
  done

  for MODE in llama deepseek; do
    # result dir: CMUNeXt-LLM-Llama_BUSI / CMUNeXt-LLM-Deepseek_BUSI
    MODE_CAP="$(echo ${MODE:0:1} | tr '[:lower:]' '[:upper:]')${MODE:1}"
    python experiments/train.py --model CMUNeXt-LLM --dataset $DS \
      --llm_mode $MODE --epochs $EPOCHS --gpu $GPU
    python experiments/eval.py --model CMUNeXt-LLM --dataset $DS \
      --llm_mode $MODE \
      --ckpt results/CMUNeXt-LLM-${MODE_CAP}_${DS}/best.pth --split test --gpu $GPU
  done
done

python experiments/collect_results.py
