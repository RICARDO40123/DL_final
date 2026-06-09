# 实验报告（阶段性记录）

> 论文：*Pre-trained LLM is a Semantic-Aware and Generalizable Segmentation Booster* (MICCAI 2025)  
> 项目路径：`/home/Final`  
> 最后更新：2026-06-09（第 1 部分：CMUNeXt 系列全部完成）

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
| 对比方法 | U_Net、UNetpp、TransUnet（**待完成**） |
| 评估指标 | IoU、F1（test 集） |

---

## 2. 实验环境

| 项目 | 配置 |
|------|------|
| 服务器 | AutoDL 远程 Linux |
| GPU | NVIDIA GeForce RTX 4090（24GB） |
| Python | 3.10 |
| 虚拟环境 | conda `llm4seg` |
| PyTorch | 2.5.1+cu121 |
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

| 参数 | 值 |
|------|-----|
| 输入尺寸 | 256 × 256 |
| batch size | 8 |
| 训练轮数 | 100 epoch |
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
| Llama-3.2-1B | ModelScope 下载 | **layer 14**（第 15 层） | 模型共 16 层；论文 README 写 layer 17 不适用于 1B，见 §6.2 |

LLM 权重路径：

- `/home/Final/weights/DeepSeek-R1-Distill-Qwen-1.5B/`
- `/home/Final/weights/Llama-3.2-1B/`

---

## 5. 已完成实验：CMUNeXt 系列（9/9 组）

### 5.1 实验命令模板

```bash
# 训练
python experiments/train.py --model CMUNeXt --dataset {DATASET} --epochs 100 --gpu 0
python experiments/train.py --model CMUNeXt-LLM --dataset {DATASET} --llm_mode deepseek --gpu 0
python experiments/train.py --model CMUNeXt-LLM --dataset {DATASET} --llm_mode llama --llm_layer 14 --gpu 0

# test 评估
python experiments/eval.py --model {MODEL} --dataset {DATASET} \
  --ckpt results/{MODEL_DIR}/best.pth --split test --gpu 0
```

### 5.2 test 集结果（主要结果表）

**表 1：CMUNeXt 系列 test 集 IoU / F1**

| 数据集 | CMUNeXt (baseline) | CMUNeXt + DeepSeek | CMUNeXt + LLaMA |
|--------|-------------------|--------------------|-----------------|
| | IoU / F1 | IoU / F1 | IoU / F1 |
| **BUSI** | 0.6700 / 0.6379 | **0.6889** / **0.6641** | 0.6636 / 0.6470 |
| **KvasirSEG** | **0.8311** / **0.9000** | 0.8101 / 0.8835 | 0.8065 / 0.8756 |
| **tnscui** | 0.7643 / 0.8449 | 0.7594 / 0.8416 | **0.7656** / **0.8476** |

> 数据来源：`results/*/test_metrics.json`，评估集为 test split，指标算法与 LLM4Seg 论文一致。

### 5.3 val 集最优结果（训练时 checkpoint 选取依据）

| 实验目录 | best epoch | val IoU | val F1 |
|----------|------------|---------|--------|
| CMUNeXt_BUSI | — | — | — |
| CMUNeXt-LLM-Deepseek_BUSI | 91 | 0.6797 | 0.6712 |
| CMUNeXt-LLM-Llama_BUSI | — | — | — |
| CMUNeXt_KvasirSEG | — | — | — |
| CMUNeXt-LLM-Deepseek_KvasirSEG | — | — | — |
| CMUNeXt-LLM-Llama_KvasirSEG | — | — | — |
| CMUNeXt_tnscui | — | 0.7650 | — |
| CMUNeXt-LLM-Deepseek_tnscui | — | — | — |
| CMUNeXt-LLM-Llama_tnscui | — | — | — |

（val 详细值见各目录 `best_val_metrics.json`，后续可补全。）

---

## 6. 初步分析与讨论

### 6.1 Table 1 结论验证（CMUNeXt + LLM vs baseline）

| 数据集 | LLM 是否优于 baseline（test IoU） | 结论 |
|--------|-----------------------------------|------|
| BUSI | DeepSeek ↑（0.689 > 0.670）；LLaMA ↓（0.664 < 0.670） | **部分符合** |
| KvasirSEG | DeepSeek ↓（0.810 < 0.831）；LLaMA ↓（0.807 < 0.831） | **不符合** |
| tnscui | DeepSeek ↓（0.759 < 0.764）；LLaMA ↑（0.766 > 0.764） | **部分符合** |

整体来看，**LLM 增益并不稳定**，在 BUSI 上 DeepSeek 有明显提升，在 KvasirSEG 上 baseline 反而更好。可能原因：

- 训练轮数（100 epoch）与论文（300 epoch）不一致；
- 超参统一化（全部用 SGD + BCEDiceLoss）与论文原始 CMUNeXt 设置有差异；
- 单次实验，未做多 seed 平均。

### 6.2 Table 2 结论验证（DeepSeek vs LLaMA）

| 数据集 | DeepSeek IoU | LLaMA IoU | 更优 |
|--------|-------------|-----------|------|
| BUSI | **0.6889** | 0.6636 | DeepSeek |
| KvasirSEG | **0.8101** | 0.8065 | DeepSeek（差距小） |
| tnscui | 0.7594 | **0.7656** | LLaMA |

**DeepSeek 在 2/3 数据集上 IoU 更高**，与论文 Table 2 趋势大致一致，但 tnscui 上 LLaMA 略胜。

### 6.3 遇到的问题与解决

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 无卡模式训练被 `Killed` | CPU 内存不足 | 加 GPU 检测，无卡时提前退出 |
| LLaMA 下载 403 | HuggingFace 未审批 + 镜像不支持 gated 模型 | 改用 ModelScope 下载 Llama-3.2-1B |
| LLaMA `index 17 is out of range` | Llama-3.2-1B 仅 16 层，README 的 layer=17 不适用 | 改用 `layer=14`（与官方源码硬编码一致） |
| method 与 LLM4Seg 指标不一致 | 各自独立实现 | 新建 `experiments/` 统一框架 |
| eval 时 LLM 加载两次 | `build_cmunext_llm` 先建默认再替换 | 不影响指标，仅多占显存 |

---

## 7. 结果文件索引

```
/home/Final/results/
├── CMUNeXt_BUSI/
│   ├── best.pth
│   ├── best_val_metrics.json
│   ├── log.txt
│   └── test_metrics.json          ← test IoU/F1
├── CMUNeXt-LLM-Deepseek_BUSI/
├── CMUNeXt-LLM-Llama_BUSI/
├── CMUNeXt_KvasirSEG/
├── CMUNeXt-LLM-Deepseek_KvasirSEG/
├── CMUNeXt-LLM-Llama_KvasirSEG/
├── CMUNeXt_tnscui/
├── CMUNeXt-LLM-Deepseek_tnscui/
└── CMUNeXt-LLM-Llama_tnscui/
```

汇总 CSV（待生成）：

```bash
python experiments/collect_results.py
# → results/all_results.csv
```

---

## 8. 待完成工作

| 序号 | 任务 | 状态 |
|------|------|------|
| 1 | CMUNeXt / CMUNeXt-LLM × 3 数据集 训练 + test 评估 | **已完成** |
| 2 | 生成 `all_results.csv` | 待做 |
| 3 | U_Net × 3 数据集 | 待做 |
| 4 | UNetpp × 3 数据集 | 待做 |
| 5 | TransUnet × 3 数据集 | 待做 |
| 6 | U_Net-LLM（论文 Table 1，可选） | 计划中 |
| 7 | 完整实验报告（含 method 对比、图表、讨论） | 进行中 |

---

## 9. 下一步计划

```bash
# 1. 汇总现有结果
python experiments/collect_results.py

# 2. method 横向对比
for DS in BUSI KvasirSEG tnscui; do
  for MODEL in U_Net UNetpp TransUnet; do
    python experiments/train.py --model $MODEL --dataset $DS --epochs 100 --gpu 0
    python experiments/eval.py --model $MODEL --dataset $DS \
      --ckpt results/${MODEL}_${DS}/best.pth --split test --gpu 0
  done
done

python experiments/collect_results.py
```

---

*（第 2 部分将在 method 基线实验完成后追加。）*
