"""
统一数据集：读取 method 格式目录 + id/*.txt 索引。
增强与归一化使用 LLM4Seg 的 albumentations 方案。
"""

import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _read_id_list(id_file: Path) -> list[str]:
    lines = id_file.read_text().strip().splitlines()
    names = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not line.endswith(".png"):
            line = line + ".png"
        names.append(line)
    return names


def build_transform(split: str, img_size: int):
    """与 LLM4Seg main.py 一致；兼容 albumentations 1.2 与 2.x。"""
    import albumentations as A

    ver = getattr(A, "__version__", "2.0")
    if ver.startswith("1."):
        from albumentations import RandomRotate90, Resize
        from albumentations.augmentations import transforms as T
        from albumentations.core.composition import Compose

        if split == "train":
            return Compose([
                RandomRotate90(), T.Flip(),
                Resize(img_size, img_size), T.Normalize(),
            ])
        return Compose([Resize(img_size, img_size), T.Normalize()])

    if split == "train":
        return A.Compose([
            A.RandomRotate90(p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Resize(img_size, img_size),
        ])
    return A.Compose([A.Resize(img_size, img_size)])


class SegDataset(Dataset):
    """
    root  = /home/Final/data/BUSI
    split = train | val | test
    样本列表来自 root/id/{split}.txt
    """

    def __init__(self, root: str, split: str, img_size: int = 256, use_id: bool = True):
        self.root = Path(root)
        self.split = split
        self.img_size = img_size
        self.transform = build_transform(split, img_size)

        id_file = self.root / "id" / f"{split}.txt"
        if use_id and id_file.exists():
            self.fnames = _read_id_list(id_file)
        else:
            img_dir = self.root / split / "image"
            self.fnames = sorted(
                f for f in os.listdir(img_dir) if f.endswith(".png") or f.endswith(".jpg")
            )

        self._check_samples()
        print(f"[{self.root.name}/{split}] {len(self.fnames)} samples")

    def _check_samples(self):
        missing = []
        for fname in self.fnames:
            img_p = self.root / self.split / "image" / fname
            mask_p = self.root / self.split / "mask" / fname
            if not img_p.exists() or not mask_p.exists():
                missing.append(fname)
        if missing:
            raise FileNotFoundError(
                f"{self.root.name}/{self.split}: {len(missing)} missing files, e.g. {missing[:3]}"
            )

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        fname = self.fnames[idx]
        case = Path(fname).stem

        image = cv2.imread(str(self.root / self.split / "image" / fname))
        label = cv2.imread(
            str(self.root / self.split / "mask" / fname), cv2.IMREAD_GRAYSCALE
        )[..., None]

        augmented = self.transform(image=image, mask=label)
        image = augmented["image"].astype("float32") / 255.0
        label = augmented["mask"].astype("float32") / 255.0

        image = torch.from_numpy(image.transpose(2, 0, 1))
        label = torch.from_numpy(label.transpose(2, 0, 1))
        return {"image": image, "label": label, "case": case}
