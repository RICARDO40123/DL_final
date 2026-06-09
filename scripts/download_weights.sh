#!/bin/bash
# 下载 LLM 权重（DeepSeek: HuggingFace；LLaMA: ModelScope）
set -e
cd /home/Final
mkdir -p weights

echo "=== 1/2 DeepSeek (HuggingFace, 已下载可跳过) ==="
if [ -f weights/DeepSeek-R1-Distill-Qwen-1.5B/model.safetensors ]; then
  echo "DeepSeek 已存在，跳过"
else
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --local-dir weights/DeepSeek-R1-Distill-Qwen-1.5B
fi

echo "=== 2/2 LLaMA (ModelScope) ==="
if [ -f weights/Llama-3.2-1B/model.safetensors ] || [ -f weights/Llama-3.2-1B/pytorch_model.bin ]; then
  echo "LLaMA 已存在，跳过"
else
  pip install -q modelscope
  # 来源: https://modelscope.cn/models/LLM-Research/Llama-3.2-1B
  python3 << 'PY'
import os, shutil
from modelscope import snapshot_download

target = "/home/Final/weights/Llama-3.2-1B"
os.makedirs("/home/Final/weights", exist_ok=True)
path = snapshot_download("LLM-Research/Llama-3.2-1B", cache_dir="/home/Final/weights/ms_cache")
if os.path.abspath(path) != os.path.abspath(target):
    if os.path.exists(target):
        shutil.rmtree(target)
    shutil.copytree(path, target)
    print("Copied to:", target)
else:
    print("Downloaded to:", path)
PY
fi

echo "=== 验证 ==="
ls -lh weights/DeepSeek-R1-Distill-Qwen-1.5B/model.safetensors 2>/dev/null || true
ls -lh weights/Llama-3.2-1B/model.safetensors 2>/dev/null || \
ls -lh weights/Llama-3.2-1B/pytorch_model.bin 2>/dev/null || \
echo "警告: LLaMA 权重文件未找到，请检查下载日志"

echo "Done."
