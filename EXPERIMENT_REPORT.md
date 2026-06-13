# 实验报告

> 论文：*Pre-trained LLM is a Semantic-Aware and Generalizable Segmentation Booster* (MICCAI 2025)  
> 项目路径：`/home/Final`  
> 实验平台：**NVIDIA GeForce RTX 4090（24GB）** @ AutoDL  
> 最后更新：2026-06-11（主实验 18 组 + BUSI 300 epoch 补充复现 2 组，全部完成）

---

## 1. 实验背景与目标

### 1.1 研究背景

论文提出 LLM4Seg：在 CNN 编码器-解码器（CMUNeXt）中嵌入**冻结的预训练 LLM 层**，以提升医学图像分割性能。论文在超声（BUSI）、内镜（KvasirSEG）、皮肤镜（tnscui）等多个数据集上验证了 LLM 的增益效果。

### 1.2 本实验目标

1. **复现 Table 1 核心结论**：CMUNeXt + LLM 优于 CMUNeXt baseline，并与 U_Net / UNetpp / TransUnet 横向对比。
2. **复现 Table 2 核心结论**：对比 CMUNeXt + LLaMA 与 CMUNeXt + DeepSeek 在不同数据集上的表现。
3. 构建**统一实验框架**（`experiments/`），保证数据读取、训练超参、评估指标（IoU + F1）一致，使横向对比公平。

### 1.3 实验范围

| 项目 | 选择 |
|------|------|
| 数据集 | BUSI、KvasirSEG、tnscui（不跑 ISIC） |
| 论文方法 | CMUNeXt、CMUNeXt-LLM（LLaMA / DeepSeek） |
| 对比方法 | U_Net、UNetpp、TransUnet |
| 评估指标 | IoU、F1（test 集） |
| 主实验总量 | **18 组**（6 模型 × 3 数据集），**全部完成**（100 epoch） |
| 补充复现 | BUSI × CMUNeXt / CMUNeXt+LLaMA，**300 epoch**（对齐 LLM4Seg 源码，**已完成**，见 §11） |
| 硬件平台 | **NVIDIA GeForce RTX 4090（24GB）**，全部实验均在此 GPU 上训练与评估 |

---

## 2. 实验环境

本报告全部实验（主实验 18 组 + BUSI 300 epoch 补充 2 组）均在 **AutoDL 租用实例** 上完成，使用单卡 **NVIDIA GeForce RTX 4090（24GB 显存）** 进行训练与 test 评估（`--gpu 0`）。CMUNeXt-LLM 模型在 batch size=8、输入 256×256 条件下可正常训练；若显存不足可将 batch size 降至 4。

| 项目 | 配置 |
|------|------|
| 云平台 | AutoDL 远程 Linux 实例 |
| **GPU** | **NVIDIA GeForce RTX 4090，24GB 显存（CUDA）** |
| CPU / 内存 | 实例默认配置（训练依赖 GPU，无卡模式会因内存不足被 Kill） |
| Python | 3.10 |
| 虚拟环境 | conda `llm4seg`（**必须在 llm4seg 环境运行**，base 环境缺 `ml_collections` 会导致 TransUnet 报错） |
| PyTorch | 2.5.1+cu121 |
| CUDA | 12.1（与 PyTorch wheel 一致） |
| transformers | 4.46.3 |
| albumentations | 1.2.0 |
| 随机种子 | 41 |

---

## 3. 数据集

### 3.1 数据目录结构（统一格式）

```
/home/Final/data/{DATASET}/
├── train/image/   train/mask/
├── val/image/     val/mask/
├── test/image/    test/mask/
└── id/
    ├── train.txt
    ├── val.txt
    └── test.txt
```

样本由 `id/*.txt` 索引，训练/验证/测试划分固定，与预处理脚本一致。

### 3.2 各数据集样本量

| 数据集 | 模态 | train | val | test | 说明 |
|--------|------|-------|-----|------|------|
| BUSI | 乳腺超声 | 624 | 78 | 78 | 良/恶性肿瘤 |
| KvasirSEG | 内镜息肉 | 800 | 100 | 100 | 息肉分割 |
| tnscui | 皮肤镜 | 2915 | 364 | 365 | 皮肤病变 |

---

## 4. 统一实验框架

### 4.1 框架设计

原有 `method/`（U_Net 等）与 `LLM4Seg/`（CMUNeXt）代码独立、数据格式与指标不统一。新建 `experiments/` 目录，实现：

- **统一数据读取**：`experiments/common/dataset.py`，以 method 目录格式 + `id/*.txt` 为准。
- **统一训练入口**：`experiments/train.py`。
- **统一评估入口**：`experiments/eval.py`（test 集 IoU + F1）。
- **统一结果汇总**：`experiments/collect_results.py` → `results/all_results.csv`。

原 `method/`、`LLM4Seg/` 源码保留不改动，模型通过薄封装 import。

### 4.2 训练超参数（以 LLM4Seg / 论文为准）

> **关于训练轮数：** LLM4Seg 官方源码（`LLM4Seg/main.py`）默认训练 **300 epoch**（`max_epoch = 300`），与论文设定一致。考虑到 300 epoch 训练耗时过长（尤其 CMUNeXt-LLM 单组实验显存占用高、耗时长），本实验统一采用 **100 epoch**，所有模型（CMUNeXt 系列及 method 基线）均以此为准，以保证横向对比公平。该差异可能影响与论文原文数值的绝对对齐，需在结果解读时予以说明。

| 参数 | 值 |
|------|-----|
| 输入尺寸 | 256 × 256 |
| batch size | 8 |
| 训练轮数 | **100 epoch**（源码默认 300，见上文说明） |
| 优化器 | SGD，lr = 0.01，momentum = 0.9，weight_decay = 1e-4 |
| 学习率调度 | poly decay：`lr × (1 - iter/max_iter)^0.9` |
| 损失函数 | BCEDiceLoss（全部模型统一） |
| 数据增强 | albumentations：RandomRotate90 + Flip + Resize + Normalize |
| 选模指标 | val IoU 最高 → 保存 `best.pth` |
| 测试后处理 | sigmoid > 0.5（不做 min-max 归一化） |

### 4.3 LLM 配置

| LLM | 权重来源 | 使用层（0-indexed） | 说明 |
|-----|----------|---------------------|------|
| DeepSeek-R1-Distill-Qwen-1.5B | HuggingFace 本地下载 | **layer 27**（第 28 层） | 模型共 28 层，与论文 README 一致 |
| Llama-3.2-1B | ModelScope 下载 | **layer 14**（第 15 层） | 模型共 16 层；论文 README 写 layer 17 不适用于 1B |

LLM 权重路径：

- `/home/Final/weights/DeepSeek-R1-Distill-Qwen-1.5B/`
- `/home/Final/weights/Llama-3.2-1B/`

---

## 5. 全部 test 集结果（主结果表）

> 数据来源：`results/*/test_metrics.json`；汇总见 `results/all_results.csv`（18 行）。

### 5.1 表 1：CMUNeXt 系列

| 数据集 | CMUNeXt (baseline) | CMUNeXt + DeepSeek | CMUNeXt + LLaMA |
|--------|-------------------|--------------------|-----------------|
| | IoU / F1 | IoU / F1 | IoU / F1 |
| **BUSI** | 0.6700 / 0.6379 | **0.6889** / **0.6641** | 0.6636 / 0.6470 |
| **KvasirSEG** | **0.8311** / **0.9000** | 0.8101 / 0.8835 | 0.8065 / 0.8756 |
| **tnscui** | 0.7643 / 0.8449 | 0.7594 / 0.8416 | **0.7656** / **0.8476** |

### 5.2 表 2：method 基线

| 数据集 | U_Net | UNetpp | TransUnet |
|--------|-------|--------|-----------|
| | IoU / F1 | IoU / F1 | IoU / F1 |
| **BUSI** | **0.6734** / 0.6127 | 0.6724 / 0.6138 | 0.6631 / 0.6321 |
| **KvasirSEG** | **0.8175** / **0.8856** | 0.8043 / 0.8795 | 0.8008 / 0.8741 |
| **tnscui** | 0.7563 / 0.8389 | 0.7485 / 0.8352 | **0.7778** / **0.8568** |

### 5.3 表 3：全模型横向对比（test IoU，**粗体**为各数据集最优）

| 数据集 | CMUNeXt | +DeepSeek | +LLaMA | U_Net | UNetpp | TransUnet |
|--------|---------|-----------|--------|-------|--------|-----------|
| **BUSI** | 0.6700 | **0.6889** | 0.6636 | 0.6734 | 0.6724 | 0.6631 |
| **KvasirSEG** | **0.8311** | 0.8101 | 0.8065 | 0.8175 | 0.8043 | 0.8008 |
| **tnscui** | 0.7643 | 0.7594 | 0.7656 | 0.7563 | 0.7485 | **0.7778** |

### 5.4 各数据集 IoU 排名

**BUSI**

| 排名 | 模型 | IoU | F1 |
|------|------|-----|-----|
| 1 | CMUNeXt + DeepSeek | **0.6889** | 0.6641 |
| 2 | U_Net | 0.6734 | 0.6127 |
| 3 | UNetpp | 0.6724 | 0.6138 |
| 4 | CMUNeXt (baseline) | 0.6700 | 0.6379 |
| 5 | CMUNeXt + LLaMA | 0.6636 | 0.6470 |
| 6 | TransUnet | 0.6631 | 0.6321 |

**KvasirSEG**

| 排名 | 模型 | IoU | F1 |
|------|------|-----|-----|
| 1 | CMUNeXt (baseline) | **0.8311** | 0.9000 |
| 2 | U_Net | 0.8175 | 0.8856 |
| 3 | CMUNeXt + DeepSeek | 0.8101 | 0.8835 |
| 4 | CMUNeXt + LLaMA | 0.8065 | 0.8756 |
| 5 | UNetpp | 0.8043 | 0.8795 |
| 6 | TransUnet | 0.8008 | 0.8741 |

**tnscui**

| 排名 | 模型 | IoU | F1 |
|------|------|-----|-----|
| 1 | TransUnet | **0.7778** | 0.8568 |
| 2 | CMUNeXt + LLaMA | 0.7656 | 0.8476 |
| 3 | CMUNeXt (baseline) | 0.7643 | 0.8449 |
| 4 | CMUNeXt + DeepSeek | 0.7594 | 0.8416 |
| 5 | U_Net | 0.7563 | 0.8389 |
| 6 | UNetpp | 0.7485 | 0.8352 |

---

## 6. val 集最优结果（checkpoint 选取依据）

| 实验目录 | best epoch | val IoU | val F1 |
|----------|------------|---------|--------|
| CMUNeXt_BUSI | 93 | 0.6275 | 0.6352 |
| CMUNeXt-LLM-Deepseek_BUSI | 91 | 0.6797 | 0.6712 |
| CMUNeXt-LLM-Llama_BUSI | 69 | 0.6853 | 0.6500 |
| CMUNeXt_KvasirSEG | 89 | 0.7882 | 0.8574 |
| CMUNeXt-LLM-Deepseek_KvasirSEG | 54 | 0.8015 | 0.8764 |
| CMUNeXt-LLM-Llama_KvasirSEG | 89 | 0.8037 | 0.8721 |
| CMUNeXt_tnscui | 99 | 0.7571 | 0.8417 |
| CMUNeXt-LLM-Deepseek_tnscui | 98 | 0.7672 | 0.8528 |
| CMUNeXt-LLM-Llama_tnscui | 76 | 0.7650 | 0.8507 |
| U_Net_BUSI | 94 | 0.7123 | 0.6245 |
| UNetpp_BUSI | 70 | 0.6808 | 0.6149 |
| TransUnet_BUSI | 98 | 0.6786 | 0.6158 |
| U_Net_KvasirSEG | 93 | 0.8064 | 0.8765 |
| UNetpp_KvasirSEG | 82 | 0.8010 | 0.8720 |
| TransUnet_KvasirSEG | 71 | 0.7868 | 0.8594 |
| U_Net_tnscui | 90 | 0.7483 | 0.8349 |
| UNetpp_tnscui | 88 | 0.7372 | 0.8237 |
| TransUnet_tnscui | 92 | 0.7705 | 0.8557 |

---

## 7. 分析与讨论

### 7.1 Table 1 结论验证（CMUNeXt + LLM vs baseline）

| 数据集 | DeepSeek vs baseline | LLaMA vs baseline | 结论 |
|--------|---------------------|-------------------|------|
| BUSI | ↑ 0.6889 > 0.6700 | ↓ 0.6636 < 0.6700 | **部分符合** |
| KvasirSEG | ↓ 0.8101 < 0.8311 | ↓ 0.8065 < 0.8311 | **不符合** |
| tnscui | ↓ 0.7594 < 0.7643 | ↑ 0.7656 > 0.7643 | **部分符合** |

LLM 增益**不稳定**：仅在 BUSI（DeepSeek）和 tnscui（LLaMA）上略优于 baseline，KvasirSEG 上 baseline 明显更强。

### 7.2 Table 2 结论验证（DeepSeek vs LLaMA）

| 数据集 | DeepSeek IoU | LLaMA IoU | 更优 |
|--------|-------------|-----------|------|
| BUSI | **0.6889** | 0.6636 | DeepSeek |
| KvasirSEG | **0.8101** | 0.8065 | DeepSeek（差距小） |
| tnscui | 0.7594 | **0.7656** | LLaMA |

DeepSeek 在 2/3 数据集上 IoU 更高，与论文 Table 2 趋势大致一致。

### 7.3 CMUNeXt 系列 vs method 基线（论文 Table 1 横向对比）

| 数据集 | 最优 CMUNeXt 变体 | IoU | 最优 method 基线 | IoU | CMUNeXt 系列是否领先 |
|--------|-------------------|-----|------------------|-----|----------------------|
| BUSI | CMUNeXt + DeepSeek | 0.6889 | U_Net | 0.6734 | **是**（+1.55 pp） |
| KvasirSEG | CMUNeXt (baseline) | 0.8311 | U_Net | 0.8175 | **是**（+1.36 pp） |
| tnscui | CMUNeXt + LLaMA | 0.7656 | TransUnet | 0.7778 | **否**（-1.22 pp） |

综合观察：

- **BUSI**：CMUNeXt + DeepSeek 为全模型最优，LLM 带来可辨识增益，也超过 U_Net 等基线。
- **KvasirSEG**：CMUNeXt baseline 最强，但 LLM 变体均不如 baseline；U_Net 为 method 中最优。说明在该数据集上 LLM 嵌入反而有负面影响。
- **tnscui**：TransUnet 全模型最优；CMUNeXt 系列整体与 U_Net 接近，LLM 仅带来微弱提升（LLaMA +0.13 pp vs baseline）。

### 7.4 可能影响因素

1. **训练轮数**：本实验 100 epoch vs 源码/论文 300 epoch（见 §4.2），LLM 分支可能未充分收敛。
2. **超参统一化**：全部模型使用相同 SGD + BCEDiceLoss，与论文原始各方法独立调参设定不同。
3. **单次实验**：seed=41，未做多 seed 平均，结果存在随机波动。
4. **数据集特性**：BUSI 样本少（624 train），KvasirSEG 病灶形态相对规整，tnscui 样本多且 TransUnet 的 ViT 结构可能更适配。

### 7.5 实验过程问题与解决

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 无卡模式训练被 `Killed` | CPU 内存不足 | 加 GPU 检测，无卡时提前退出 |
| LLaMA 下载 403 | HuggingFace gated 模型 | 改用 ModelScope 下载 Llama-3.2-1B |
| LLaMA `index 17 is out of range` | 1B 模型仅 16 层 | 改用 `layer=14` |
| method 与 LLM4Seg 指标不一致 | 各自独立实现 | 新建 `experiments/` 统一框架 |
| eval 时 LLM 加载两次 | `build_cmunext_llm` 实现问题 | 不影响指标，仅多占显存 |
| TransUnet_tnscui 首次失败 | 在 `(base)` 环境运行，缺 `ml_collections` | 切换 `conda activate llm4seg` 后重跑成功 |
| `U_Net_tnscui` 首次中断 | 手动停止（epoch 70/100） | 不支持断点续训，从头重跑完成 |

---

## 8. 结论

本实验在 **NVIDIA RTX 4090（24GB）** 上，于 BUSI、KvasirSEG、tnscui 三个数据集以统一框架完成了 **18 组**主实验（CMUNeXt 系列 9 组 + method 基线 9 组），并在 BUSI 上补充完成 **2 组** 300 epoch 复现，主要结论如下：

1. **LLM 增益不稳定**：DeepSeek 在 BUSI 上有效，LLaMA 在 tnscui 上微弱有效，KvasirSEG 上 LLM 均不如 CMUNeXt baseline。
2. **DeepSeek vs LLaMA**：DeepSeek 在 2/3 数据集 IoU 更高，与论文 Table 2 趋势基本一致。
3. **与 method 基线对比**：CMUNeXt 系列在 BUSI、KvasirSEG 上整体领先或持平；tnscui 上 TransUnet 最优，CMUNeXt 系列未占据优势。
4. **与论文差距**：受 100 epoch（vs 300）、单次 seed、超参统一化等因素影响，部分结论仅为**趋势性复现**，数值不宜与原文直接逐项对齐。

---

## 9. 结果文件索引

```
/home/Final/results/                ← 100 epoch 主实验
├── all_results.csv                 ← 18 行汇总
├── CMUNeXt_{BUSI,KvasirSEG,tnscui}/
├── CMUNeXt-LLM-Deepseek_{BUSI,KvasirSEG,tnscui}/
├── CMUNeXt-LLM-Llama_{BUSI,KvasirSEG,tnscui}/
├── U_Net_{BUSI,KvasirSEG,tnscui}/
├── UNetpp_{BUSI,KvasirSEG,tnscui}/
└── TransUnet_{BUSI,KvasirSEG,tnscui}/

/home/Final/results_300ep/          ← 300 epoch 补充复现（仅 BUSI）
├── all_results.csv                 ← 2 行汇总
├── CMUNeXt_BUSI/
└── CMUNeXt-LLM-Llama_BUSI/
    每个目录含：best.pth、best_val_metrics.json、log.txt、test_metrics.json
```

重新生成汇总：

```bash
conda activate llm4seg
cd /home/Final
python experiments/collect_results.py                              # 100 epoch
python experiments/collect_results.py --results_root results_300ep # 300 epoch
```

---

## 10. 待办（可选扩展）

| 序号 | 任务 | 状态 |
|------|------|------|
| 1 | CMUNeXt / CMUNeXt-LLM × 3 数据集 | **已完成** |
| 2 | U_Net / UNetpp / TransUnet × 3 数据集 | **已完成** |
| 3 | `all_results.csv` 汇总 | **已完成**（18 行） |
| 4 | 实验报告 | **已完成** |
| 5 | U_Net-LLM（论文 Table 1 扩展，可选） | 未做 |
| 6 | 多 seed 平均（提升结论可靠性） | 未做 |
| 7 | 300 epoch 对照实验（BUSI，CMUNeXt + LLaMA） | **已完成**（§11） |

---

## 11. 补充复现：BUSI 300 epoch（对齐 LLM4Seg 源码）

### 11.1 设计说明

- **主实验**（§5）：三数据集 × 六模型，统一 **100 epoch**，结果在 `results/`，**不改动、不覆盖**。
- **补充实验**：仅在样本量最小的 **BUSI** 上，对论文方法跑 **300 epoch**（与 `LLM4Seg/main.py` 的 `max_epoch=300` 一致）。
- **模型范围**：CMUNeXt baseline、CMUNeXt + LLaMA（2 组）；DeepSeek 与 method 基线不在此次 300 epoch 范围内。
- **结果目录**：`results_300ep/`（与 `results/` 完全隔离）。

### 11.2 运行命令

```bash
conda activate llm4seg
cd /home/Final

# 一键脚本（推荐）
bash experiments/scripts/run_busi_300ep.sh
```

或手动逐条：

```bash
RESULTS=/home/Final/results_300ep

python experiments/train.py --model CMUNeXt --dataset BUSI \
  --epochs 300 --results_root $RESULTS --gpu 0
python experiments/eval.py --model CMUNeXt --dataset BUSI \
  --ckpt $RESULTS/CMUNeXt_BUSI/best.pth \
  --results_root $RESULTS --split test --gpu 0

python experiments/train.py --model CMUNeXt-LLM --dataset BUSI \
  --llm_mode llama --llm_layer 14 \
  --epochs 300 --results_root $RESULTS --gpu 0
python experiments/eval.py --model CMUNeXt-LLM --dataset BUSI \
  --llm_mode llama --llm_layer 14 \
  --ckpt $RESULTS/CMUNeXt-LLM-Llama_BUSI/best.pth \
  --results_root $RESULTS --split test --gpu 0

python experiments/collect_results.py --results_root $RESULTS
# → results_300ep/all_results.csv
```

### 11.3 test 集结果（已完成）

| 模型 | 100 epoch（`results/`） | 300 epoch（`results_300ep/`） | Δ IoU |
|------|-------------------------|-------------------------------|-------|
| CMUNeXt | 0.6700 / 0.6379 | **0.6893** / **0.6749** | +0.0193 |
| CMUNeXt + LLaMA | 0.6636 / 0.6470 | 0.6876 / 0.6458 | +0.0240 |

汇总文件：`results_300ep/all_results.csv`（2 行）。

### 11.4 val 集最优 checkpoint

| 实验目录 | best epoch | val IoU | val F1 | 训练轮数 |
|----------|------------|---------|--------|----------|
| CMUNeXt_BUSI（300ep） | 102 | 0.7123 | 0.6474 | 300 |
| CMUNeXt-LLM-Llama_BUSI（300ep） | 168 | 0.7158 | 0.6419 | 300 |

### 11.5 分析与讨论

1. **epoch 对齐**：本补充实验在 BUSI 上按 LLM4Seg 源码设定训练 300 epoch，满足作业「按原文设定复现」的要求；主实验 100 epoch 结果保留于 `results/`，未被覆盖。
2. **300 vs 100 epoch**：两组模型在 300 epoch 下 test IoU 均高于 100 epoch（baseline +1.93 pp，LLaMA +2.40 pp），说明 BUSI 上 100 epoch 可能尚未充分收敛。
3. **LLM vs baseline（300 epoch）**：CMUNeXt baseline（0.6893）仍略高于 CMUNeXt + LLaMA（0.6876），**LLaMA 在 300 epoch 下仍未超过 baseline**；与 100 epoch 结论一致。
4. **横向参照**：100 epoch 下 BUSI 最优 CMUNeXt 变体为 CMUNeXt + DeepSeek（0.6889）；300 epoch baseline（0.6893）与之接近，进一步训练主要提升的是 baseline 本身。

---

## 附录：实验命令

```bash
conda activate llm4seg
cd /home/Final

# CMUNeXt 系列
python experiments/train.py --model CMUNeXt --dataset {DATASET} --epochs 100 --gpu 0
python experiments/train.py --model CMUNeXt-LLM --dataset {DATASET} --llm_mode deepseek --gpu 0
python experiments/train.py --model CMUNeXt-LLM --dataset {DATASET} --llm_mode llama --llm_layer 14 --gpu 0

# method 基线
for DS in BUSI KvasirSEG tnscui; do
  for MODEL in U_Net UNetpp TransUnet; do
    python experiments/train.py --model $MODEL --dataset $DS --epochs 100 --gpu 0
    python experiments/eval.py --model $MODEL --dataset $DS \
      --ckpt results/${MODEL}_${DS}/best.pth --split test --gpu 0
  done
done

python experiments/collect_results.py

# BUSI 300 epoch 补充复现（结果在 results_300ep/，见 §11）
bash experiments/scripts/run_busi_300ep.sh
```
