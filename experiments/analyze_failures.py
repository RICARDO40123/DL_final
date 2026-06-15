#!/usr/bin/env python3
"""Per-sample failure analysis: rank worst cases and export visualizations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.common.config import TrainConfig
from experiments.common.dataset import SegDataset
from experiments.common.metrics import compute_iou_f1
from experiments.common.utils import seed_everything
from experiments.common.llm_weights import DEEPSEEK_PATH, LLAMA_PATH
from experiments.models import build_model


def patch_llm_for_device(device: torch.device):
    """LLM4Seg 源码硬编码 .cuda()；评估脚本需兼容 CPU/GPU。"""
    import network.llm4seg as llm_mod

    def generate_2d_sin_cos_positional_encoding(height, width):
        token = height * width
        sin_y = torch.sin(torch.arange(token).view(1, token, 1))
        cos_x = torch.cos(torch.arange(token).view(1, token, 1))
        return sin_y.to(device), cos_x.to(device)

    llm_mod.generate_2d_sin_cos_positional_encoding = generate_2d_sin_cos_positional_encoding


def _single_llm_layer(mode: str, layer: int, device: torch.device):
    from transformers import AutoConfig

    if mode == "deepseek":
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer

        config = AutoConfig.from_pretrained(
            str(DEEPSEEK_PATH), local_files_only=True, trust_remote_code=True
        )
        return Qwen2DecoderLayer(config, layer_idx=layer)

    from transformers.models.llama.modeling_llama import LlamaDecoderLayer

    config = AutoConfig.from_pretrained(
        str(LLAMA_PATH), local_files_only=True, trust_remote_code=True
    )
    return LlamaDecoderLayer(config, layer_idx=layer)


ATTN_MODELS = ("CMUNeXt-LLM-AttnPost", "CMUNeXt-LLM-AttnPre")


def load_model(cfg: TrainConfig, ckpt: str, device: torch.device):
    """Load segmentation model; CMUNeXt-LLM uses single-layer LLM for analysis."""
    if cfg.model in ATTN_MODELS:
        model = build_model(cfg).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        if hasattr(model, "llm4seg"):
            model.llm4seg.sin = model.llm4seg.sin.to(device)
            model.llm4seg.cos = model.llm4seg.cos.to(device)
        return model

    if cfg.model != "CMUNeXt-LLM":
        model = build_model(cfg).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        return model

    patch_llm_for_device(device)
    import gc
    import network.llm4seg as llm_mod
    from network.CMUNeXt import cmunext_llm

    sin, cos = llm_mod.generate_2d_sin_cos_positional_encoding(16, 16)

    def get_llama(h=16, w=16, layer=14):
        return sin, cos, _single_llm_layer("llama", layer, device)

    def get_deepseek(h=16, w=16, layer=27):
        return sin, cos, _single_llm_layer("deepseek", layer, device)

    llm_mod.get_llama = get_llama
    llm_mod.get_deepseek = get_deepseek

    model = cmunext_llm(
        unfreeze=cfg.llm_unfreeze,
        need_init=cfg.llm_need_init,
        mode=cfg.llm_mode,
    )
    del model.llm4seg
    gc.collect()

    from network.llm4seg import LLM4Seg

    model.llm4seg = LLM4Seg(
        unfreeze=cfg.llm_unfreeze,
        need_init=cfg.llm_need_init,
        mode=cfg.llm_mode,
        channel=256,
        layer=cfg.llm_layer,
        h=16,
        w=16,
    )
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device)
    model.llm4seg.sin = model.llm4seg.sin.to(device)
    model.llm4seg.cos = model.llm4seg.cos.to(device)
    model.eval()
    return model


def parse_args():
    p = argparse.ArgumentParser(description="Failure case analysis (per-sample IoU + viz)")
    p.add_argument("--model", type=str, default="CMUNeXt-LLM")
    p.add_argument("--dataset", type=str, default="BUSI")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--llm_mode", type=str, default="deepseek", choices=["llama", "deepseek"])
    p.add_argument("--llm_layer", type=int, default=None)
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--data_root", type=str, default="/home/Final/data")
    p.add_argument("--results_root", type=str, default="/home/Final/results")
    p.add_argument("--output_dir", type=str, default=None)
    p.add_argument("--top_k", type=int, default=10)
    p.add_argument("--compare_ckpt", type=str, default=None, help="baseline ckpt for same-sample IoU")
    p.add_argument("--compare_model", type=str, default="CMUNeXt")
    p.add_argument("--robustness", action="store_true", help="noise/brightness stress on worst-k")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    return p.parse_args()


def resolve_device(gpu: int, device_arg: str | None) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    print("警告：未检测到 GPU，使用 CPU（LLM 模型可能较慢）。")
    return torch.device("cpu")


def lesion_class(fname: str) -> str:
    lower = fname.lower()
    if lower.startswith("malignant"):
        return "malignant"
    if lower.startswith("benign"):
        return "benign"
    return "unknown"


def image_features(gt_mask: np.ndarray, pred_mask: np.ndarray) -> dict:
    gt = gt_mask > 0.5
    pred = pred_mask > 0.5
    gt_area = int(gt.sum())
    pred_area = int(pred.sum())
    total = gt.size
    gt_ratio = gt_area / total
    pred_ratio = pred_area / total
    area_ratio = pred_area / (gt_area + 1e-6)

    if area_ratio < 0.7:
        seg_mode = "under_segmentation"
    elif area_ratio > 1.3:
        seg_mode = "over_segmentation"
    else:
        seg_mode = "boundary_error"

    if gt_ratio < 0.03:
        size_mode = "small_lesion"
    elif gt_ratio > 0.15:
        size_mode = "large_lesion"
    else:
        size_mode = "medium_lesion"

    # Mean intensity contrast: lesion vs background (grayscale)
    return {
        "gt_area_px": gt_area,
        "pred_area_px": pred_area,
        "gt_area_ratio": round(float(gt_ratio), 4),
        "pred_area_ratio": round(float(pred_ratio), 4),
        "pred_gt_area_ratio": round(float(area_ratio), 4),
        "segmentation_mode": seg_mode,
        "size_mode": size_mode,
    }


def evaluate_samples(model, dataset: SegDataset, device: torch.device) -> list[dict]:
    rows = []
    with torch.no_grad():
        for idx in range(len(dataset)):
            batch = dataset[idx]
            image = batch["image"].unsqueeze(0).to(device)
            label = batch["label"].unsqueeze(0)
            output = model(image)
            iou, f1 = compute_iou_f1(output, label)

            fname = dataset.fnames[idx]
            pred = (torch.sigmoid(output).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
            gt = (label.squeeze().numpy() > 0.5).astype(np.uint8)

            rows.append({
                "idx": idx,
                "fname": fname,
                "case": batch["case"],
                "class": lesion_class(fname),
                "IoU": round(float(iou), 4),
                "F1": round(float(f1), 4),
                "features": image_features(gt, pred),
                "_pred": pred,
                "_gt": gt,
            })
    return rows


def load_display_pair(root: Path, split: str, fname: str, img_size: int):
    image = cv2.imread(str(root / split / "image" / fname))
    mask = cv2.imread(str(root / split / "mask" / fname), cv2.IMREAD_GRAYSCALE)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
    mask_bin = (mask > 127).astype(np.uint8)
    return image, mask_bin


def overlay_mask(image: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = image.copy()
    gt_only = gt & ~pred
    pred_only = pred & ~gt
    overlap = gt & pred
    out[gt_only > 0] = [255, 80, 80]
    out[pred_only > 0] = [80, 255, 80]
    out[overlap > 0] = [255, 255, 80]
    return out


def save_case_figure(
    out_path: Path,
    image: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    title: str,
):
    overlay = overlay_mask(image, gt, pred)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    panels = [
        ("Input", image),
        ("Ground Truth", gt, "gray"),
        ("Prediction", pred, "gray"),
        ("Overlay (R=GT, G=Pred, Y=Both)", overlay),
    ]
    for ax, panel in zip(axes, panels):
        if len(panel) == 2:
            ax.imshow(panel[1])
        else:
            ax.imshow(panel[1], cmap=panel[2], vmin=0, vmax=1)
        ax.set_title(panel[0], fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def robustness_drop(model, dataset: SegDataset, device: torch.device, fname: str, img_size: int):
    root = dataset.root
    split = dataset.split
    image_bgr = cv2.imread(str(root / split / "image" / fname))
    mask = cv2.imread(str(root / split / "mask" / fname), cv2.IMREAD_GRAYSCALE)[..., None]

    def run_aug(extra=None):
        import albumentations as A

        ver = getattr(A, "__version__", "2.0")
        if ver.startswith("1."):
            from albumentations import Resize
            from albumentations.augmentations import transforms as T
            from albumentations.core.composition import Compose

            steps = []
            if extra == "noise":
                steps.append(A.GaussNoise(var_limit=(20.0, 40.0), p=1.0))
            elif extra == "brightness":
                steps.append(A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0))
            steps.extend([Resize(img_size, img_size), T.Normalize()])
            aug = Compose(steps)
        else:
            steps = []
            if extra == "noise":
                steps.append(A.GaussNoise(var_limit=(20.0, 40.0), p=1.0))
            elif extra == "brightness":
                steps.append(A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0))
            steps.append(A.Resize(img_size, img_size))
            aug = A.Compose(steps)

        sample = aug(image=image_bgr, mask=mask)
        img = torch.from_numpy(sample["image"].astype("float32").transpose(2, 0, 1) / 255.0).unsqueeze(0).to(device)
        lbl = torch.from_numpy(sample["mask"].astype("float32").transpose(2, 0, 1) / 255.0).unsqueeze(0)
        with torch.no_grad():
            out = model(img)
        iou, f1 = compute_iou_f1(out, lbl)
        return round(float(iou), 4), round(float(f1), 4)

    clean_iou, clean_f1 = run_aug(None)
    noise_iou, noise_f1 = run_aug("noise")
    bright_iou, bright_f1 = run_aug("brightness")
    return {
        "clean": {"IoU": clean_iou, "F1": clean_f1},
        "gaussian_noise": {"IoU": noise_iou, "F1": noise_f1, "delta_IoU": round(noise_iou - clean_iou, 4)},
        "brightness_shift": {"IoU": bright_iou, "F1": bright_f1, "delta_IoU": round(bright_iou - clean_iou, 4)},
    }


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.gpu, args.device)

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

    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg.result_dir()) / "failure_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "figures"
    vis_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(args.data_root) / args.dataset
    dataset = SegDataset(str(data_path), args.split, img_size=args.img_size)

    print(f"Loading model from {args.ckpt}")
    model = load_model(cfg, args.ckpt, device)
    rows = evaluate_samples(model, dataset, device)

    compare_map = {}
    if args.compare_ckpt:
        cmp_cfg = TrainConfig(
            model=args.compare_model,
            dataset=args.dataset,
            data_root=args.data_root,
            results_root=args.results_root,
            img_size=args.img_size,
            seed=args.seed,
            gpu=args.gpu,
            llm_mode=args.llm_mode if "LLM" in args.compare_model else None,
            llm_layer=args.llm_layer,
        )
        cmp_cfg.apply_model_defaults()
        print(f"Loading compare model from {args.compare_ckpt}")
        cmp_model = load_model(cmp_cfg, args.compare_ckpt, device)
        cmp_rows = evaluate_samples(cmp_model, dataset, device)
        compare_map = {r["fname"]: {"IoU": r["IoU"], "F1": r["F1"]} for r in cmp_rows}
        del cmp_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sorted_rows = sorted(rows, key=lambda r: r["IoU"])
    worst = sorted_rows[: args.top_k]
    best = sorted(rows, key=lambda r: r["IoU"], reverse=True)[:3]

    export_rows = []
    for rank, row in enumerate(worst, start=1):
        fname = row["fname"]
        image, gt_raw = load_display_pair(data_path, args.split, fname, args.img_size)
        pred = row.pop("_pred")
        gt = row.pop("_gt")
        title = f"#{rank} {fname} | IoU={row['IoU']:.4f} | {row['class']}"
        fig_path = vis_dir / f"worst_{rank:02d}_{Path(fname).stem.replace(' ', '_')}.png"
        save_case_figure(fig_path, image, gt_raw, pred, title)

        entry = {k: v for k, v in row.items()}
        entry["rank"] = rank
        entry["figure"] = str(fig_path.relative_to(out_dir))
        if fname in compare_map:
            entry["baseline"] = compare_map[fname]
            entry["baseline_delta_IoU"] = round(compare_map[fname]["IoU"] - row["IoU"], 4)
        if args.robustness:
            entry["robustness"] = robustness_drop(model, dataset, device, fname, args.img_size)
        export_rows.append(entry)

    for row in rows:
        row.pop("_pred", None)
        row.pop("_gt", None)

    summary = {
        "model": cfg.model,
        "llm_mode": cfg.llm_mode,
        "dataset": cfg.dataset,
        "split": args.split,
        "ckpt": args.ckpt,
        "num_samples": len(rows),
        "mean_IoU": round(float(np.mean([r["IoU"] for r in rows])), 4),
        "mean_F1": round(float(np.mean([r["F1"] for r in rows])), 4),
        "worst_k": args.top_k,
        "class_distribution_all": {
            c: sum(1 for r in rows if r["class"] == c) for c in ["benign", "malignant", "unknown"]
        },
        "class_distribution_worst": {
            c: sum(1 for r in export_rows if r["class"] == c) for c in ["benign", "malignant", "unknown"]
        },
        "failure_mode_counts": {},
    }
    for r in export_rows:
        mode = r["features"]["segmentation_mode"]
        summary["failure_mode_counts"][mode] = summary["failure_mode_counts"].get(mode, 0) + 1

    payload = {
        "summary": summary,
        "worst_cases": export_rows,
        "best_cases": [{k: v for k, v in r.items() if not k.startswith("_")} for r in best],
        "all_samples": rows,
    }

    json_path = out_dir / "failure_analysis.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Saved analysis -> {json_path}")
    print(f"Saved figures  -> {vis_dir}")
    print("Worst 10 IoU:", [r["IoU"] for r in export_rows])


if __name__ == "__main__":
    main()
