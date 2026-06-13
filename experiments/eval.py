#!/usr/bin/env python3
"""统一评估入口：test/val 集 IoU + F1。"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common.config import DATASETS, TrainConfig
from experiments.common.dataset import SegDataset
from experiments.common.metrics import evaluate_loader
from experiments.common.utils import seed_everything
from experiments.models import SUPPORTED_MODELS, build_model


def parse_args():
    p = argparse.ArgumentParser(description="Unified segmentation evaluation")
    p.add_argument("--model", type=str, required=True, choices=SUPPORTED_MODELS)
    p.add_argument("--dataset", type=str, required=True, choices=DATASETS)
    p.add_argument("--ckpt", type=str, required=True, help="path to best.pth")
    p.add_argument("--split", type=str, default="test", choices=["test", "val"])
    p.add_argument("--data_root", type=str, default="/home/Final/data")
    p.add_argument("--results_root", type=str, default="/home/Final/results")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--llm_mode", type=str, default=None, choices=["llama", "deepseek"])
    p.add_argument("--llm_layer", type=int, default=None)
    p.add_argument("--output", type=str, default=None, help="output json path")
    return p.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        print("错误：未检测到 GPU（当前可能是 AutoDL 无卡模式）。")
        print("请开启 GPU（4090）后再运行评估。")
        raise SystemExit(1)

    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.gpu}")

    cfg = TrainConfig(
        model=args.model,
        dataset=args.dataset,
        data_root=args.data_root,
        results_root=args.results_root,
        img_size=args.img_size,
        seed=args.seed,
        gpu=args.gpu,
        llm_mode=args.llm_mode,
        llm_layer=args.llm_layer,
    )
    cfg.apply_model_defaults()

    data_path = os.path.join(cfg.data_root, cfg.dataset)
    dataset = SegDataset(data_path, args.split, img_size=cfg.img_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1)

    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    _, iou, f1 = evaluate_loader(model, loader, device)

    epochs = None
    sidecar = Path(args.ckpt).parent / "best_val_metrics.json"
    if sidecar.exists():
        with open(sidecar) as f:
            epochs = json.load(f).get("epochs")

    result = {
        "model": cfg.model,
        "llm_mode": cfg.llm_mode,
        "dataset": cfg.dataset,
        "split": args.split,
        "epochs": epochs,
        "IoU": round(iou, 4),
        "F1": round(f1, 4),
        "num_samples": len(dataset),
        "ckpt": args.ckpt,
    }

    print(f"{cfg.model}|{cfg.llm_mode or '-'}|{cfg.dataset}|{args.split}|IoU={iou:.4f}|F1={f1:.4f}")

    if args.output:
        out_path = args.output
    else:
        out_path = os.path.join(cfg.result_dir(), f"{args.split}_metrics.json")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
