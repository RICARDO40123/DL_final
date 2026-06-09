#!/usr/bin/env python3
"""从 ModelScope 下载 Llama-3.2-1B（无需 HuggingFace 审批）。"""

import argparse
from pathlib import Path

DEFAULT_DIR = "/home/Final/weights/Llama-3.2-1B"
# 论文用 base 模型，不要用 Instruct 版
MODEL_ID = "LLM-Research/Llama-3.2-1B"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", type=str, default=DEFAULT_DIR)
    parser.add_argument("--model_id", type=str, default=MODEL_ID)
    args = parser.parse_args()

    try:
        from modelscope import snapshot_download
    except ImportError:
        print("请先安装: pip install modelscope")
        raise SystemExit(1)

    out = Path(args.local_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"从 ModelScope 下载: {args.model_id}")
    print(f"保存到: {out}")

    path = snapshot_download(args.model_id, local_dir=str(out))
    print(f"下载完成: {path}")

    weights = list(out.rglob("model*.safetensors")) + list(out.rglob("*.bin"))
    if weights:
        for w in weights:
            print(f"  权重文件: {w} ({w.stat().st_size / 1024**3:.2f} GB)")
    else:
        print("警告: 未找到 model.safetensors，请检查下载目录")


if __name__ == "__main__":
    main()
