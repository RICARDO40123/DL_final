#!/usr/bin/env bash
# 续跑 tnscui 上剩余的 method 基线实验（3 组：U_Net / UNetpp / TransUnet）
# U_Net_tnscui 不支持断点续训，会从头重跑 100 epoch

set -euo pipefail
cd /home/Final

echo "=== 清除 U_Net_tnscui 不完整产物 ==="
rm -rf results/U_Net_tnscui

for MODEL in U_Net UNetpp TransUnet; do
  echo "=== Train: ${MODEL} × tnscui ==="
  python experiments/train.py --model "$MODEL" --dataset tnscui --epochs 100 --gpu 0

  echo "=== Eval: ${MODEL} × tnscui (test) ==="
  python experiments/eval.py --model "$MODEL" --dataset tnscui \
    --ckpt "results/${MODEL}_tnscui/best.pth" --split test --gpu 0
done

echo "=== 汇总全部结果 ==="
python experiments/collect_results.py

echo "=== 完成 ==="
