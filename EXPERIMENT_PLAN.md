# 深度学习大作业实验复现 Plan

> 项目根目录：`/home/Final`  
> 原则：**不修改任何现有代码文件**，仅新增脚本、软链接、结果目录。  
> 数据集：BUSI、ISIC2017、ISIC2018、KvasirSEG、tnscui（**不跑 ISIC** 时只执行 BUSI / KvasirSEG / tnscui）。

---

## 目录

1. [项目现状确认](#1-项目现状确认)
2. [环境搭建](#2-环境搭建)
3. [绕过 method/ 硬编码路径](#3-绕过-method-硬编码路径)
4. [LLM4Seg 数据预处理](#4-llm4seg-数据预处理)
5. [下载 LLM 权重](#5-下载-llm-权重)
6. [统一超参数约定](#6-统一超参数约定)
7. [训练与测试命令全集](#7-训练与测试命令全集)
8. [LLM4Seg 测试集评估脚本](#8-llm4seg-测试集评估脚本)
9. [统一结果汇总 CSV](#9-统一结果汇总-csv)
10. [实验结论验证对照](#10-实验结论验证对照)
11. [推荐执行顺序](#11-推荐执行顺序)
12. [已知风险与后续修复项](#12-已知风险与后续修复项)

---

## 1. 项目现状确认

### 1.1 目录结构

```
/home/Final/
├── data/
│   ├── BUSI/          train|val|test/{image,mask}/ + id/{train,val,test}.txt
│   ├── ISIC2017/
│   ├── ISIC2018/
│   ├── KvasirSEG/
│   └── tnscui/
├── LLM4Seg/           main.py, dataloader/, network/, utils/
├── method/
│   ├── U_Net/         train_2d_BIN.py, test_2d_BIN.py
│   ├── UNetpp/        train_2d_BIN.py, test_2d_BIN.py
│   └── TransUnet/     train_2d_BIN.py, test_2d_BIN.py
├── results/
│   ├── method/
│   └── llm4seg/{checkpoint,logs}/
├── scripts/           （本 plan 新增，存放辅助脚本）
└── EXPERIMENT_PLAN.md （本文件）
```

### 1.2 数据格式差异（预处理必须处理）

| 项目 | 现有 `data/` 格式 | LLM4Seg 要求 |
|------|-------------------|--------------|
| 图像路径 | `{split}/image/{name}.png` | `{base_dir}/images/{case}.png` |
| 掩码路径 | `{split}/mask/{name}.png` | `{base_dir}/masks/0/{case}.png` |
| 划分方式 | `id/train.txt` 等，每行**带** `.png` | txt 列表索引，每行**不带** `.png` |
| 样本池 | train/val/test 分目录 | 全部合并到同一 `images/` + `masks/0/`，靠 txt 划分 |

**示例：**

- `data/BUSI/id/train.txt` 内容：`benign (10).png`
- LLM4Seg txt 应为：`benign (10)`
- LLM4Seg 加载：`images/benign (10).png`

### 1.3 样本量

| 数据集 | train | val | test | 合计 |
|--------|-------|-----|------|------|
| BUSI | 623 | 77 | 77 | 777 |
| ISIC2017 | 2000 | 150 | 600 | 2750 |
| ISIC2018 | 2075 | 259 | 260 | 2594 |
| KvasirSEG | 800 | 100 | 100 | 1000 |
| tnscui | 2915 | 364 | 365 | 3644 |

### 1.4 method/ 硬编码路径

`train_2d_BIN.py` / `test_2d_BIN.py` 在匹配 `--dataset BUSI` 等时，会将路径**覆盖**为：

```
/public/ywc/JBHI_result/data/{DATASET}/
```

`--train_path` / `--test_path` 命令行参数会被覆盖，**必须通过软链接解决**（见 Step 3）。

---

## 2. 环境搭建

```bash
cd /home/Final

python3 -m venv .venv
source .venv/bin/activate

# PyTorch（按服务器 CUDA 版本选择，示例 cu121）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 项目依赖
pip install -r requirements.txt
```

### 2.1 完整 pip 包清单

```bash
# 核心
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# LLM4Seg 必需
pip install transformers==4.46.3 albumentations==1.2.0

# method/ 必需
pip install timm

# 共用 & 脚本
pip install "numpy<2.0" scikit-learn opencv-python-headless \
            scipy matplotlib pillow pandas huggingface_hub accelerate safetensors
```

---

## 3. 绕过 method/ 硬编码路径

```bash
sudo mkdir -p /public/ywc/JBHI_result
sudo ln -sfn /home/Final/data /public/ywc/JBHI_result/data
sudo mkdir -p /public/ywc/JBHI_result/Result
sudo ln -sfn /home/Final/results/method /public/ywc/JBHI_result/Result
```

验证：

```bash
ls /public/ywc/JBHI_result/data/BUSI/train/image/ | head -3
```

---

## 4. LLM4Seg 数据预处理

> **禁止**使用 `LLM4Seg/split.py`（会随机 7:3 重划分，与 `id/` 不一致）。

### 4.1 创建脚本

保存为 `/home/Final/scripts/prepare_llm4seg_data.py`：

```python
#!/usr/bin/env python3
"""为 LLM4Seg 生成数据目录（软链接）和 txt 列表，与 data/*/id/ 划分一致。"""
import os
from pathlib import Path

ROOT = Path("/home/Final")
SRC_ROOT = ROOT / "data"
DST_ROOT = ROOT / "LLM4Seg" / "data"

DATASETS = {
    "BUSI": "busi",
    "ISIC2017": "isic2017",
    "ISIC2018": "isic2018",
    "KvasirSEG": "kvasirseg",
    "tnscui": "tnscui",
}

SPLITS = ["train", "val", "test"]


def strip_png(name: str) -> str:
    name = name.strip()
    return name[:-4] if name.endswith(".png") else name


def link_split_samples(src_ds: Path, dst_ds: Path, split: str):
    img_src = src_ds / split / "image"
    mask_src = src_ds / split / "mask"
    img_dst = dst_ds / "images"
    mask_dst = dst_ds / "masks" / "0"
    img_dst.mkdir(parents=True, exist_ok=True)
    mask_dst.mkdir(parents=True, exist_ok=True)

    for fname in os.listdir(img_src):
        if not fname.endswith(".png"):
            continue
        src_img = img_src / fname
        src_mask = mask_src / fname
        dst_img = img_dst / fname
        dst_mask = mask_dst / fname
        if not dst_img.exists():
            os.symlink(src_img.resolve(), dst_img)
        if src_mask.exists() and not dst_mask.exists():
            os.symlink(src_mask.resolve(), dst_mask)


def write_txt_list(src_id_file: Path, dst_txt: Path):
    lines = src_id_file.read_text().strip().splitlines()
    cases = [strip_png(l) for l in lines if l.strip()]
    dst_txt.write_text("\n".join(cases) + "\n")
    print(f"  wrote {dst_txt.name}: {len(cases)} cases")


def process_dataset(src_name: str, dst_name: str):
    src_ds = SRC_ROOT / src_name
    dst_ds = DST_ROOT / dst_name
    print(f"\n=== {src_name} -> {dst_ds} ===")

    for split in SPLITS:
        link_split_samples(src_ds, dst_ds, split)

    id_dir = src_ds / "id"
    write_txt_list(id_dir / "train.txt", dst_ds / f"{dst_name}_train.txt")
    write_txt_list(id_dir / "val.txt",   dst_ds / f"{dst_name}_val.txt")
    write_txt_list(id_dir / "test.txt",  dst_ds / f"{dst_name}_test.txt")

    images = set(p.stem for p in (dst_ds / "images").glob("*.png"))
    for split in SPLITS:
        txt = dst_ds / f"{dst_name}_{split}.txt"
        cases = [l.strip() for l in txt.read_text().splitlines() if l.strip()]
        missing = [c for c in cases if c not in images]
        if missing:
            raise RuntimeError(f"{src_name}/{split}: {len(missing)} missing, e.g. {missing[:3]}")


if __name__ == "__main__":
    DST_ROOT.mkdir(parents=True, exist_ok=True)
    for src, dst in DATASETS.items():
        process_dataset(src, dst)
    print("\nAll done.")
```

### 4.2 执行

```bash
mkdir -p /home/Final/scripts
python3 /home/Final/scripts/prepare_llm4seg_data.py
```

### 4.3 验证

```bash
# BUSI 样本总数
ls /home/Final/LLM4Seg/data/busi/images/ | wc -l    # 期望 777

# txt 无 .png 后缀
head -3 /home/Final/LLM4Seg/data/busi/busi_train.txt

# 与 id/ 划分一致
diff <(sed 's/\.png$//' /home/Final/data/BUSI/id/train.txt | sort) \
     <(sort /home/Final/LLM4Seg/data/busi/busi_train.txt)
# 无输出 = 一致
```

### 4.4 预处理后 LLM4Seg 数据目录

```
LLM4Seg/data/
├── busi/
│   ├── images/          # 777 个软链接
│   ├── masks/0/
│   ├── busi_train.txt   # 623 行，无 .png
│   ├── busi_val.txt     # 77 行
│   └── busi_test.txt    # 77 行
├── isic2017/  ...
├── isic2018/  ...
├── kvasirseg/ ...
└── tnscui/    ...
```

---

## 5. 下载 LLM 权重

### 5.1 方案 A（推荐）：DeepSeek，无需申请权限

```bash
pip install huggingface_hub

# 可选：国内镜像
export HF_ENDPOINT=https://hf-mirror.com

huggingface-cli download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --local-dir /home/Final/weights/DeepSeek-R1-Distill-Qwen-1.5B
```

### 5.2 方案 B：LLaMA 3.2-1B（需 HuggingFace 审批）

```bash
# 1. 在 https://huggingface.co/meta-llama/Llama-3.2-1B 申请访问
# 2. 登录
huggingface-cli login

huggingface-cli download meta-llama/Llama-3.2-1B \
  --local-dir /home/Final/weights/Llama-3.2-1B
```

### 5.3 论文 Table 2 层数配置

| 配置 | `--mode` | `--layer` | 说明 |
|------|----------|-----------|------|
| CMUNeXt + LLaMA | `llama` | `17` | 第 18 层（0-indexed） |
| CMUNeXt + DeepSeek | `deepseek` | `27` | 第 28 层（0-indexed） |

> **已知问题**：`main.py` 的 `--layer` 目前未传入 `CMUNeXt_LLM`（`CMUNeXt.py` 第 172 行写死 `layer=14`）。复现 Table 2 前需修复，见 [§12](#12-已知风险与后续修复项)。

---

## 6. 统一超参数约定

| 项目 | method/ (U_Net / UNetpp / TransUnet) | LLM4Seg |
|------|--------------------------------------|---------|
| 输入尺寸 | 352 | 256（代码内固定） |
| 优化器 | AdamW, lr=1e-4 | SGD, lr=0.01 |
| batch size | 16 | 8 |
| epoch | 100（实际 99 轮，`range(1,100)`） | 300 |
| 选模指标 | val Dice 最高 | val IoU 最高 |
| 随机种子 | 200 | 41（代码内固定） |

### method/ 结果目录命名（代码自动生成）

```
/home/Final/results/method/{ModelName}_{Dataset}_Aug_100_0.0001_0.0001_16_352_0.5_0.1_200_200/
```

| 方法 | ModelName | 权重文件名 |
|------|-----------|------------|
| U_Net | `U_Net` | `U_Net.pth` |
| UNetpp | `NestedUNet` | `NestedUNet.pth` |
| TransUnet | `TransUnet` | `TransUnet.pth` |

---

## 7. 训练与测试命令全集

### 7.0 公共环境

```bash
cd /home/Final
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0   # 按实际 GPU 修改

METHOD_COMMON="--epoch 100 --lr 1e-4 --wd 1e-4 --batchsize 16 --img_size 352 --seed 200 --augmentation Aug"

declare -A LLM4SEG_DIRS=(
  [BUSI]="busi"
  [ISIC2017]="isic2017"
  [ISIC2018]="isic2018"
  [KvasirSEG]="kvasirseg"
  [tnscui]="tnscui"
)

# 不跑 ISIC 时使用：
# DATASETS="BUSI KvasirSEG tnscui"
DATASETS="BUSI ISIC2017 ISIC2018 KvasirSEG tnscui"
```

---

### 7.1 U_Net × 5 数据集

**训练：**

```bash
cd /home/Final/method/U_Net
for DS in $DATASETS; do
  python train_2d_BIN.py --dataset $DS \
    --train_save /home/Final/results/method/U_Net_ \
    $METHOD_COMMON \
    2>&1 | tee /home/Final/results/method/U_Net_${DS}.log
done
```

**测试：**

```bash
cd /home/Final/method/U_Net
for DS in $DATASETS; do
  python test_2d_BIN.py --dataset $DS \
    --train_save /home/Final/results/method/U_Net_ \
    --pth_path U_Net.pth \
    $METHOD_COMMON \
    2>&1 | tee /home/Final/results/method/U_Net_${DS}_test.log
done
```

---

### 7.2 UNetpp × 5 数据集

**训练：**

```bash
cd /home/Final/method/UNetpp
for DS in $DATASETS; do
  python train_2d_BIN.py --dataset $DS \
    --train_save /home/Final/results/method/NestedUNet_ \
    $METHOD_COMMON \
    2>&1 | tee /home/Final/results/method/UNetpp_${DS}.log
done
```

**测试：**

```bash
cd /home/Final/method/UNetpp
for DS in $DATASETS; do
  python test_2d_BIN.py --dataset $DS \
    --train_save /home/Final/results/method/NestedUNet_ \
    --pth_path NestedUNet.pth \
    $METHOD_COMMON \
    2>&1 | tee /home/Final/results/method/UNetpp_${DS}_test.log
done
```

---

### 7.3 TransUnet × 5 数据集

**训练：**

```bash
cd /home/Final/method/TransUnet
for DS in $DATASETS; do
  python train_2d_BIN.py --dataset $DS \
    --train_save /home/Final/results/method/TransUnet_ \
    $METHOD_COMMON \
    2>&1 | tee /home/Final/results/method/TransUnet_${DS}.log
done
```

**测试：**

```bash
cd /home/Final/method/TransUnet
for DS in $DATASETS; do
  python test_2d_BIN.py --dataset $DS \
    --train_save /home/Final/results/method/TransUnet_ \
    --pth_path TransUnet.pth \
    $METHOD_COMMON \
    2>&1 | tee /home/Final/results/method/TransUnet_${DS}_test.log
done
```

---

### 7.4 LLM4Seg — CMUNeXt baseline × 5 数据集

```bash
cd /home/Final/LLM4Seg
mkdir -p /home/Final/results/llm4seg/{checkpoint,logs}

for DS in $DATASETS; do
  DIR=${LLM4SEG_DIRS[$DS]}
  python main.py \
    --model CMUNeXt \
    --base_dir ./data/${DIR} \
    --train_file_dir ${DIR}_train.txt \
    --val_file_dir ${DIR}_val.txt \
    --base_lr 0.01 --batch_size 8 \
    2>&1 | tee /home/Final/results/llm4seg/logs/CMUNeXt_${DS}.log
  mv checkpoint/CMUNeXt_model_${DIR}_train.pth \
     /home/Final/results/llm4seg/checkpoint/CMUNeXt_${DS}.pth
done
```

---

### 7.5 LLM4Seg — CMUNeXt-LLM + LLaMA（Table 1 & Table 2）

```bash
cd /home/Final/LLM4Seg

for DS in $DATASETS; do
  DIR=${LLM4SEG_DIRS[$DS]}
  python main.py \
    --model CMUNeXt-LLM \
    --mode llama \
    --layer 17 \
    --base_dir ./data/${DIR} \
    --train_file_dir ${DIR}_train.txt \
    --val_file_dir ${DIR}_val.txt \
    --base_lr 0.01 --batch_size 8 \
    2>&1 | tee /home/Final/results/llm4seg/logs/CMUNeXt-LLM-LLaMA_${DS}.log
  mv checkpoint/CMUNeXt-LLM_model_${DIR}_train.pth \
     /home/Final/results/llm4seg/checkpoint/CMUNeXt-LLM-LLaMA_${DS}.pth
done
```

---

### 7.6 LLM4Seg — CMUNeXt-LLM + DeepSeek（Table 2 对比）

```bash
cd /home/Final/LLM4Seg

for DS in $DATASETS; do
  DIR=${LLM4SEG_DIRS[$DS]}
  python main.py \
    --model CMUNeXt-LLM \
    --mode deepseek \
    --layer 27 \
    --base_dir ./data/${DIR} \
    --train_file_dir ${DIR}_train.txt \
    --val_file_dir ${DIR}_val.txt \
    --base_lr 0.01 --batch_size 8 \
    2>&1 | tee /home/Final/results/llm4seg/logs/CMUNeXt-LLM-DeepSeek_${DS}.log
  mv checkpoint/CMUNeXt-LLM_model_${DIR}_train.pth \
     /home/Final/results/llm4seg/checkpoint/CMUNeXt-LLM-DeepSeek_${DS}.pth
done
```

---

### 7.7 实验总量

| 配置 | 不跑 ISIC（3 数据集） | 全量（5 数据集） |
|------|----------------------|------------------|
| U_Net / UNetpp / TransUnet | 3 × 3 = 9 | 3 × 5 = 15 |
| CMUNeXt / CMUNeXt-LLM-LLaMA / CMUNeXt-LLM-DeepSeek | 3 × 3 = 9 | 3 × 5 = 15 |
| **合计** | **18 组训练** | **30 组训练** |

---

## 8. LLM4Seg 测试集评估脚本

`main.py` 只有 val，没有 test。新增 `/home/Final/scripts/eval_llm4seg_test.py`：

```python
#!/usr/bin/env python3
"""在 test 集上评估 LLM4Seg 模型，输出 IoU 和 F1。"""
import os, sys, argparse
import cv2
import numpy as np
import torch
from albumentations import Resize
from albumentations.augmentations import transforms
from albumentations.core.composition import Compose

sys.path.insert(0, "/home/Final/LLM4Seg")
from network.CMUNeXt import cmunext, cmunext_llm
from utils.metrics import iou_score

DATASET_MAP = {
    "BUSI": "busi", "ISIC2017": "isic2017", "ISIC2018": "isic2018",
    "KvasirSEG": "kvasirseg", "tnscui": "tnscui",
}

def load_samples(base_dir, test_txt):
    with open(os.path.join(base_dir, test_txt)) as f:
        return [l.strip() for l in f if l.strip()]

def eval_model(model, base_dir, cases):
    transform = Compose([Resize(256, 256), transforms.Normalize()])
    ious, f1s = [], []
    model.eval()
    with torch.no_grad():
        for case in cases:
            img = cv2.imread(os.path.join(base_dir, "images", case + ".png"))
            lbl = cv2.imread(os.path.join(base_dir, "masks", "0", case + ".png"),
                             cv2.IMREAD_GRAYSCALE)[..., None]
            aug = transform(image=img, mask=lbl)
            image = aug["image"].astype("float32") / 255
            label = aug["mask"].astype("float32") / 255
            image = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).cuda()
            label = torch.from_numpy(label.transpose(2, 0, 1)).unsqueeze(0).cuda()
            out = model(image)
            iou, _, _, _, f1, _, _ = iou_score(out, label)
            ious.append(iou)
            f1s.append(f1)
    return np.mean(ious), np.mean(f1s)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["CMUNeXt", "CMUNeXt-LLM"])
    parser.add_argument("--mode", default="llama", choices=["llama", "deepseek"])
    parser.add_argument("--dataset", required=True, choices=list(DATASET_MAP.keys()))
    parser.add_argument("--ckpt", required=True)
    args = parser.parse_args()

    dname = DATASET_MAP[args.dataset]
    base_dir = f"/home/Final/LLM4Seg/data/{dname}"
    cases = load_samples(base_dir, f"{dname}_test.txt")

    if args.model == "CMUNeXt":
        model = cmunext()
    else:
        model = cmunext_llm(unfreeze=False, need_init=False, mode=args.mode)
    model.load_state_dict(torch.load(args.ckpt, map_location="cuda"))
    model.cuda()

    iou, f1 = eval_model(model, base_dir, cases)
    print(f"{args.model}|{args.mode}|{args.dataset}|IoU={iou:.4f}|F1={f1:.4f}")
```

**批量评估：**

```bash
for DS in BUSI KvasirSEG tnscui; do
  python3 /home/Final/scripts/eval_llm4seg_test.py \
    --model CMUNeXt --dataset $DS \
    --ckpt /home/Final/results/llm4seg/checkpoint/CMUNeXt_${DS}.pth \
    2>&1 | tee /home/Final/results/llm4seg/logs/eval_CMUNeXt_${DS}.log

  python3 /home/Final/scripts/eval_llm4seg_test.py \
    --model CMUNeXt-LLM --mode llama --dataset $DS \
    --ckpt /home/Final/results/llm4seg/checkpoint/CMUNeXt-LLM-LLaMA_${DS}.pth \
    2>&1 | tee /home/Final/results/llm4seg/logs/eval_CMUNeXt-LLM-LLaMA_${DS}.log

  python3 /home/Final/scripts/eval_llm4seg_test.py \
    --model CMUNeXt-LLM --mode deepseek --dataset $DS \
    --ckpt /home/Final/results/llm4seg/checkpoint/CMUNeXt-LLM-DeepSeek_${DS}.pth \
    2>&1 | tee /home/Final/results/llm4seg/logs/eval_CMUNeXt-LLM-DeepSeek_${DS}.log
done
```

---

## 9. 统一结果汇总 CSV

新增 `/home/Final/scripts/collect_results.py`：

```python
#!/usr/bin/env python3
"""汇总所有方法 × 数据集在 test 集上的 IoU 和 F1 到 CSV。"""
import re, csv
import numpy as np
from pathlib import Path

ROOT = Path("/home/Final")
OUT_CSV = ROOT / "results" / "all_results.csv"

DATASETS = ["BUSI", "ISIC2017", "ISIC2018", "KvasirSEG", "tnscui"]
METHOD_MODELS = {
    "U_Net":     ("U_Net",      "U_Net.pth"),
    "UNetpp":    ("NestedUNet", "NestedUNet.pth"),
    "TransUnet": ("TransUnet",  "TransUnet.pth"),
}

def parse_method_test_log(log_path):
    text = Path(log_path).read_text()
    iou_m  = re.search(r"Jacard Score:\s*([\d.]+)", text)
    dice_m = re.search(r"Dice Score:\s*([\d.]+)", text)
    if not iou_m:
        return None
    return {"IoU": float(iou_m.group(1)), "Dice": float(dice_m.group(1)) if dice_m else None}

def parse_llm4seg_eval(text):
    m = re.search(r"IoU=([\d.]+)\|F1=([\d.]+)", text)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)

def parse_llm4seg_train_best(log_path):
    best_iou, best_f1 = 0.0, 0.0
    for line in Path(log_path).read_text().splitlines():
        m = re.search(r"val_iou\s*([\d.]+).*val_F1\s*([\d.]+)", line)
        if m:
            iou, f1 = float(m.group(1)), float(m.group(2))
            if iou > best_iou:
                best_iou, best_f1 = iou, f1
    return best_iou, best_f1

def main():
    rows = []

    for method, (model_name, _) in METHOD_MODELS.items():
        for ds in DATASETS:
            save_dir = ROOT / "results" / "method" / \
                f"{model_name}_{ds}_Aug_100_0.0001_0.0001_16_352_0.5_0.1_200_200"
            test_log = save_dir / "test_result.txt"
            row = {"Method": method, "Variant": "baseline", "LLM": "-",
                   "Dataset": ds, "Split": "test", "IoU": "", "F1": "", "Source": ""}
            if test_log.exists():
                p = parse_method_test_log(test_log)
                if p:
                    row["IoU"] = f"{p['IoU']:.4f}"
                    row["Source"] = str(test_log)
            rows.append(row)

    llm4seg_variants = [
        ("CMUNeXt",           "-",        "CMUNeXt"),
        ("CMUNeXt-LLM",       "LLaMA",    "CMUNeXt-LLM-LLaMA"),
        ("CMUNeXt-LLM",       "DeepSeek", "CMUNeXt-LLM-DeepSeek"),
    ]
    for variant, llm, prefix in llm4seg_variants:
        for ds in DATASETS:
            row = {"Method": "CMUNeXt", "Variant": variant, "LLM": llm,
                   "Dataset": ds, "Split": "test", "IoU": "", "F1": "", "Source": ""}
            eval_log = ROOT / "results" / "llm4seg" / "logs" / f"eval_{prefix}_{ds}.log"
            if eval_log.exists():
                iou, f1 = parse_llm4seg_eval(eval_log.read_text())
                if iou is not None:
                    row["IoU"] = f"{iou:.4f}"
                    row["F1"]  = f"{f1:.4f}"
                    row["Source"] = str(eval_log)
            else:
                train_log = ROOT / "results" / "llm4seg" / "logs" / f"{prefix}_{ds}.log"
                if train_log.exists():
                    iou, f1 = parse_llm4seg_train_best(train_log)
                    row["IoU"] = f"{iou:.4f}"
                    row["F1"]  = f"{f1:.4f}"
                    row["Split"] = "val(best)"
                    row["Source"] = str(train_log)
            rows.append(row)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "Method", "Variant", "LLM", "Dataset", "Split", "IoU", "F1", "Source"])
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows -> {OUT_CSV}")

if __name__ == "__main__":
    main()
```

**执行汇总：**

```bash
python3 /home/Final/scripts/collect_results.py
# 输出：/home/Final/results/all_results.csv
```

**CSV 列说明：**

| 列 | 含义 |
|----|------|
| Method | U_Net / UNetpp / TransUnet / CMUNeXt |
| Variant | baseline / CMUNeXt / CMUNeXt-LLM |
| LLM | - / LLaMA / DeepSeek |
| Dataset | BUSI / KvasirSEG / tnscui 等 |
| Split | test 或 val(best) |
| IoU | 交并比 |
| F1 | F1 分数 |
| Source | 结果来源文件路径 |

> method/ 的 `test_2d_BIN.py` 只输出 Dice 和 Jacard(IoU)，不输出 F1。如需 method/ 的 F1，需额外编写 `eval_method_test_f1.py` 在 test 集重算 precision/recall/F1。

---

## 10. 实验结论验证对照

### Table 1

| 论文结论 | 验证方式 |
|----------|----------|
| CMUNeXt+LLaMA > CMUNeXt baseline | 比较 `CMUNeXt-LLM-LLaMA` vs `CMUNeXt` 各数据集 test IoU/F1 |
| CMUNeXt+LLaMA > U_Net / UNetpp / TransUnet | CSV 横向对比 |
| UNet+LLM > UNet baseline | **当前仓库无 UNet+LLM 实现**，method/ 仅有 U_Net baseline |

### Table 2

| 论文结论 | 验证方式 |
|----------|----------|
| CMUNeXt+LLaMA vs CMUNeXt+DeepSeek | 比较 `CMUNeXt-LLM-LLaMA` vs `CMUNeXt-LLM-DeepSeek` 同数据集 test 指标 |

---

## 11. 推荐执行顺序

```
Step 1  环境搭建 (pip install)
   ↓
Step 2  软链接 /public/ywc/...
   ↓
Step 3  数据预处理 (prepare_llm4seg_data.py)
   ↓
Step 4  下载 LLM 权重
   ↓
Step 6  method/ 训练 + 测试  ──┐
Step 6  LLM4Seg 训练           ├── 可双卡并行
   ↓                           │
Step 7  LLM4Seg test 评估  ────┘
   ↓
Step 8  collect_results.py → all_results.csv
```

### 时间估算（单卡）

| 阶段 | 耗时 |
|------|------|
| 数据预处理 | < 5 min |
| method/ 每组 ~100 epoch | 0.5–3 h |
| LLM4Seg CMUNeXt 300 epoch | 1–4 h |
| LLM4Seg-LLM 300 epoch | 2–6 h |
| **3 数据集 × 6 配置（不跑 ISIC）** | **约 2–5 天** |

### 双卡并行建议

- GPU 0：method/ 训练（显存占用小）
- GPU 1：LLM4Seg-LLM 训练（显存大，可将 `--batch_size` 降至 4）

---

## 12. 已知风险与后续修复项

| # | 问题 | 影响 | 建议 |
|---|------|------|------|
| 1 | `main.py --layer` 未传入 `CMUNeXt_LLM`（写死 layer=14） | Table 2 层数不对 | 修改 `CMUNeXt.py` 使 `cmunext_llm` 接收并传递 `layer` |
| 2 | method/ `--train_path` 被 dataset 名覆盖 | 必须用软链接 | Step 3 已解决；或后续改代码用 `/home/Final/data` |
| 3 | 输入尺寸 method 352 vs LLM4Seg 256 | 横向对比不公平 | 报告中说明；或统一尺寸后重训 |
| 4 | epoch 不一致：method 99 vs LLM4Seg 300 | 对比有偏 | 严格复现需统一轮数 |
| 5 | 无 UNet+LLM 实现 | Table 1 该项无法复现 | 引用论文数值或自行集成 LLM4Seg 模块 |
| 6 | method/ test 不输出 F1 | CSV 缺 F1 列 | 编写 `eval_method_test_f1.py` 补算 |

---

## 附录：一键启动脚本模板

保存为 `/home/Final/scripts/run_all.sh`（按需取消注释）：

```bash
#!/bin/bash
set -e
cd /home/Final
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0

DATASETS="BUSI KvasirSEG tnscui"
METHOD_COMMON="--epoch 100 --lr 1e-4 --wd 1e-4 --batchsize 16 --img_size 352 --seed 200 --augmentation Aug"

# --- 数据预处理（首次运行）---
# python3 scripts/prepare_llm4seg_data.py

# --- method 训练 ---
# for DS in $DATASETS; do
#   cd /home/Final/method/U_Net && python train_2d_BIN.py --dataset $DS --train_save /home/Final/results/method/U_Net_ $METHOD_COMMON
# done

# --- LLM4Seg 训练 ---
# cd /home/Final/LLM4Seg
# for DS in $DATASETS; do
#   DIR=$(case $DS in BUSI) echo busi;; KvasirSEG) echo kvasirseg;; tnscui) echo tnscui;; esac)
#   python main.py --model CMUNeXt --base_dir ./data/$DIR --train_file_dir ${DIR}_train.txt --val_file_dir ${DIR}_val.txt
# done

# --- 汇总 ---
# python3 scripts/collect_results.py
```

```bash
chmod +x /home/Final/scripts/run_all.sh
```
