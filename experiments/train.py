#!/usr/bin/env python3
"""统一训练入口。"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common.config import DATASETS, TrainConfig
from experiments.common.trainer import train
from experiments.common.utils import seed_everything
from experiments.models import SUPPORTED_MODELS


def parse_args():
    p = argparse.ArgumentParser(description="Unified segmentation training")
    p.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    p.add_argument("--dataset", type=str, required=True, choices=DATASETS)
    p.add_argument("--data_root", type=str, default="/home/Final/data")
    p.add_argument("--results_root", type=str, default="/home/Final/results")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8,
                   help="4090 默认 8；CMUNeXt-LLM 显存紧可改 4")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--base_lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--llm_mode", type=str, default=None, choices=["llama", "deepseek"])
    p.add_argument("--llm_layer", type=int, default=None)
    p.add_argument("--llm_unfreeze", action="store_true")
    p.add_argument("--llm_need_init", action="store_true")
    return p.parse_args()


def main():
    import torch

    args = parse_args()
    if not torch.cuda.is_available():
        print("错误：未检测到 GPU（当前可能是 AutoDL 无卡模式）。")
        print("请在 AutoDL 控制台开启 GPU（4090）后再运行训练。")
        raise SystemExit(1)

    seed_everything(args.seed)

    cfg = TrainConfig(
        model=args.model,
        dataset=args.dataset,
        data_root=args.data_root,
        results_root=args.results_root,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        base_lr=args.base_lr,
        seed=args.seed,
        gpu=args.gpu,
        llm_mode=args.llm_mode,
        llm_layer=args.llm_layer,
        llm_unfreeze=args.llm_unfreeze,
        llm_need_init=args.llm_need_init,
    )
    train(cfg)


if __name__ == "__main__":
    main()
