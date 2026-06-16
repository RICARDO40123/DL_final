# 实验报告

> 论文：*Pre-trained LLM is a Semantic-Aware and Generalizable Segmentation Booster* (MICCAI 2025)  
> 项目路径：`/home/Final`  
> 实验平台：**NVIDIA GeForce RTX 4090（24GB）** @ AutoDL  
> 最后更新：2026-06-15（主实验 + §12 失败分析 + §13 EMCAD 改进 + §14 U_Net-LLM 扩展已完成）

---

## 1. 实验背景与目标

### 1.1 研究背景

论文提出 LLM4Seg：在 CNN 编码器-解码器（CMUNeXt）中嵌入**冻结的预训练 LLM 层**，以提升医学图像分割性能。论文在超声（BUSI）、内镜（KvasirSEG）、皮肤镜（tnscui）等多个数据集上验证了 LLM 的增益效果。

### 1.2 本实验目标

1. **复现 Table 1 核心结论**：CMUNeXt + LLM 优于 CMUNeXt baseline，并与 U_Net / UNetpp / TransUnet 横向对比。
2. **复现 Table 2 核心结论**：对比 CMUNeXt + LLaMA 与 CMUNeXt + DeepSeek 在不同数据集上的表现。
3. 构建**统一实验框架**（`experiments/`），保证数据读取、训练超参、评估指标（IoU + F1）一致，使横向对比公平。
4. **扩展 Table 1（可选）**：实现并验证 **U_Net + LLM**（论文 Table 1 中 UNet+LLM > UNet 子项），见 §14。

### 1.3 实验范围


| 项目         | 选择                                                                        |
| ---------- | ------------------------------------------------------------------------- |
| 数据集        | BUSI、KvasirSEG、tnscui（不跑 ISIC）                                            |
| 论文方法       | CMUNeXt、CMUNeXt-LLM（LLaMA / DeepSeek）                                     |
| 对比方法       | U_Net、UNetpp、TransUnet                                                    |
| 评估指标       | IoU、F1（test 集）                                                            |
| 主实验总量      | **18 组**（6 模型 × 3 数据集），**全部完成**（100 epoch）                                |
| Table 1 扩展 | **U_Net-LLM** × BUSI ×（DeepSeek + LLaMA），**2 组**，**已完成**（见 §14）           |
| 补充复现       | BUSI × CMUNeXt / CMUNeXt+LLaMA，**300 epoch**（对齐 LLM4Seg 源码，**已完成**，见 §11） |
| 硬件平台       | **NVIDIA GeForce RTX 4090（24GB）**，全部实验均在此 GPU 上训练与评估                      |


---

## 2. 实验环境

本报告全部实验（主实验 18 组 + BUSI 300 epoch 补充 2 组）均在 **AutoDL 租用实例** 上完成，使用单卡 **NVIDIA GeForce RTX 4090（24GB 显存）** 进行训练与 test 评估（`--gpu 0`）。CMUNeXt-LLM 模型在 batch size=8、输入 256×256 条件下可正常训练；若显存不足可将 batch size 降至 4。


| 项目             | 配置                                                                               |
| -------------- | -------------------------------------------------------------------------------- |
| 云平台            | AutoDL 远程 Linux 实例                                                               |
| **GPU**        | **NVIDIA GeForce RTX 4090，24GB 显存（CUDA）**                                        |
| CPU / 内存       | 实例默认配置（训练依赖 GPU，无卡模式会因内存不足被 Kill）                                                |
| Python         | 3.10                                                                             |
| 虚拟环境           | conda `llm4seg`（**必须在 llm4seg 环境运行**，base 环境缺 `ml_collections` 会导致 TransUnet 报错） |
| PyTorch        | 2.5.1+cu121                                                                      |
| CUDA           | 12.1（与 PyTorch wheel 一致）                                                         |
| transformers   | 4.46.3                                                                           |
| albumentations | 1.2.0                                                                            |
| 随机种子           | 41                                                                               |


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


| 数据集       | 模态   | train | val | test | 说明     |
| --------- | ---- | ----- | --- | ---- | ------ |
| BUSI      | 乳腺超声 | 624   | 78  | 78   | 良/恶性肿瘤 |
| KvasirSEG | 内镜息肉 | 800   | 100 | 100  | 息肉分割   |
| tnscui    | 皮肤镜  | 2915  | 364 | 365  | 皮肤病变   |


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


| 参数         | 值                                                         |
| ---------- | --------------------------------------------------------- |
| 输入尺寸       | 256 × 256                                                 |
| batch size | 8                                                         |
| 训练轮数       | **100 epoch**（源码默认 300，见上文说明）                             |
| 优化器        | SGD，lr = 0.01，momentum = 0.9，weight_decay = 1e-4          |
| 学习率调度      | poly decay：`lr × (1 - iter/max_iter)^0.9`                 |
| 损失函数       | BCEDiceLoss（全部模型统一）                                       |
| 数据增强       | albumentations：RandomRotate90 + Flip + Resize + Normalize |
| 选模指标       | val IoU 最高 → 保存 `best.pth`                                |
| 测试后处理      | sigmoid > 0.5（不做 min-max 归一化）                             |


### 4.3 LLM 配置


| LLM                           | 权重来源             | 使用层（0-indexed）       | 说明                                    |
| ----------------------------- | ---------------- | -------------------- | ------------------------------------- |
| DeepSeek-R1-Distill-Qwen-1.5B | HuggingFace 本地下载 | **layer 27**（第 28 层） | 模型共 28 层，与论文 README 一致                |
| Llama-3.2-1B                  | ModelScope 下载    | **layer 14**（第 15 层） | 模型共 16 层；论文 README 写 layer 17 不适用于 1B |


LLM 权重路径：

- `/home/Final/weights/DeepSeek-R1-Distill-Qwen-1.5B/`
- `/home/Final/weights/Llama-3.2-1B/`

---

## 5. 全部 test 集结果（主结果表）

> 数据来源：`results/*/test_metrics.json`；汇总见 `results/all_results.csv`（**20 行**，含 §14 U_Net-LLM 2 组）。

### 5.1 表 1：CMUNeXt 系列


| 数据集           | CMUNeXt (baseline)      | CMUNeXt + DeepSeek      | CMUNeXt + LLaMA         |
| ------------- | ----------------------- | ----------------------- | ----------------------- |
|               | IoU / F1                | IoU / F1                | IoU / F1                |
| **BUSI**      | 0.6700 / 0.6379         | **0.6889** / **0.6641** | 0.6636 / 0.6470         |
| **KvasirSEG** | **0.8311** / **0.9000** | 0.8101 / 0.8835         | 0.8065 / 0.8756         |
| **tnscui**    | 0.7643 / 0.8449         | 0.7594 / 0.8416         | **0.7656** / **0.8476** |


### 5.2 表 2：method 基线


| 数据集           | U_Net                   | UNetpp          | TransUnet               |
| ------------- | ----------------------- | --------------- | ----------------------- |
|               | IoU / F1                | IoU / F1        | IoU / F1                |
| **BUSI**      | **0.6734** / 0.6127     | 0.6724 / 0.6138 | 0.6631 / 0.6321         |
| **KvasirSEG** | **0.8175** / **0.8856** | 0.8043 / 0.8795 | 0.8008 / 0.8741         |
| **tnscui**    | 0.7563 / 0.8389         | 0.7485 / 0.8352 | **0.7778** / **0.8568** |


### 5.3 表 3：全模型横向对比（test IoU，**粗体**为各数据集最优）


| 数据集           | CMUNeXt    | +DeepSeek  | +LLaMA | U_Net  | UNetpp | TransUnet  |
| ------------- | ---------- | ---------- | ------ | ------ | ------ | ---------- |
| **BUSI**      | 0.6700     | **0.6889** | 0.6636 | 0.6734 | 0.6724 | 0.6631     |
| **KvasirSEG** | **0.8311** | 0.8101     | 0.8065 | 0.8175 | 0.8043 | 0.8008     |
| **tnscui**    | 0.7643     | 0.7594     | 0.7656 | 0.7563 | 0.7485 | **0.7778** |


### 5.4 各数据集 IoU 排名

**BUSI**（含 §14 U_Net-LLM）


| 排名  | 模型                 | IoU        | F1     |
| --- | ------------------ | ---------- | ------ |
| 1   | CMUNeXt + DeepSeek | **0.6889** | 0.6641 |
| 2   | U_Net + DeepSeek   | 0.6824     | 0.6523 |
| 3   | U_Net              | 0.6734     | 0.6127 |
| 4   | UNetpp             | 0.6724     | 0.6138 |
| 5   | CMUNeXt (baseline) | 0.6700     | 0.6379 |
| 6   | CMUNeXt + LLaMA    | 0.6636     | 0.6470 |
| 7   | TransUnet          | 0.6631     | 0.6321 |
| 8   | U_Net + LLaMA      | 0.6552     | 0.6232 |


**KvasirSEG**


| 排名  | 模型                 | IoU        | F1     |
| --- | ------------------ | ---------- | ------ |
| 1   | CMUNeXt (baseline) | **0.8311** | 0.9000 |
| 2   | U_Net              | 0.8175     | 0.8856 |
| 3   | CMUNeXt + DeepSeek | 0.8101     | 0.8835 |
| 4   | CMUNeXt + LLaMA    | 0.8065     | 0.8756 |
| 5   | UNetpp             | 0.8043     | 0.8795 |
| 6   | TransUnet          | 0.8008     | 0.8741 |


**tnscui**


| 排名  | 模型                 | IoU        | F1     |
| --- | ------------------ | ---------- | ------ |
| 1   | TransUnet          | **0.7778** | 0.8568 |
| 2   | CMUNeXt + LLaMA    | 0.7656     | 0.8476 |
| 3   | CMUNeXt (baseline) | 0.7643     | 0.8449 |
| 4   | CMUNeXt + DeepSeek | 0.7594     | 0.8416 |
| 5   | U_Net              | 0.7563     | 0.8389 |
| 6   | UNetpp             | 0.7485     | 0.8352 |


---

## 6. val 集最优结果（checkpoint 选取依据）


| 实验目录                           | best epoch | val IoU | val F1 |
| ------------------------------ | ---------- | ------- | ------ |
| CMUNeXt_BUSI                   | 93         | 0.6275  | 0.6352 |
| CMUNeXt-LLM-Deepseek_BUSI      | 91         | 0.6797  | 0.6712 |
| CMUNeXt-LLM-Llama_BUSI         | 69         | 0.6853  | 0.6500 |
| CMUNeXt_KvasirSEG              | 89         | 0.7882  | 0.8574 |
| CMUNeXt-LLM-Deepseek_KvasirSEG | 54         | 0.8015  | 0.8764 |
| CMUNeXt-LLM-Llama_KvasirSEG    | 89         | 0.8037  | 0.8721 |
| CMUNeXt_tnscui                 | 99         | 0.7571  | 0.8417 |
| CMUNeXt-LLM-Deepseek_tnscui    | 98         | 0.7672  | 0.8528 |
| CMUNeXt-LLM-Llama_tnscui       | 76         | 0.7650  | 0.8507 |
| U_Net_BUSI                     | 94         | 0.7123  | 0.6245 |
| U_Net-LLM-Deepseek_BUSI        | 93         | 0.6525  | 0.6342 |
| U_Net-LLM-Llama_BUSI           | 85         | 0.6496  | 0.6152 |
| UNetpp_BUSI                    | 70         | 0.6808  | 0.6149 |
| TransUnet_BUSI                 | 98         | 0.6786  | 0.6158 |
| U_Net_KvasirSEG                | 93         | 0.8064  | 0.8765 |
| UNetpp_KvasirSEG               | 82         | 0.8010  | 0.8720 |
| TransUnet_KvasirSEG            | 71         | 0.7868  | 0.8594 |
| U_Net_tnscui                   | 90         | 0.7483  | 0.8349 |
| UNetpp_tnscui                  | 88         | 0.7372  | 0.8237 |
| TransUnet_tnscui               | 92         | 0.7705  | 0.8557 |


---

## 7. 分析与讨论

### 7.1 Table 1 结论验证（CMUNeXt + LLM vs baseline）


| 数据集       | DeepSeek vs baseline | LLaMA vs baseline | 结论       |
| --------- | -------------------- | ----------------- | -------- |
| BUSI      | ↑ 0.6889 > 0.6700    | ↓ 0.6636 < 0.6700 | **部分符合** |
| KvasirSEG | ↓ 0.8101 < 0.8311    | ↓ 0.8065 < 0.8311 | **不符合**  |
| tnscui    | ↓ 0.7594 < 0.7643    | ↑ 0.7656 > 0.7643 | **部分符合** |


LLM 增益**不稳定**：仅在 BUSI（DeepSeek）和 tnscui（LLaMA）上略优于 baseline，KvasirSEG 上 baseline 明显更强。

### 7.2 Table 2 结论验证（DeepSeek vs LLaMA）


| 数据集       | DeepSeek IoU | LLaMA IoU  | 更优            |
| --------- | ------------ | ---------- | ------------- |
| BUSI      | **0.6889**   | 0.6636     | DeepSeek      |
| KvasirSEG | **0.8101**   | 0.8065     | DeepSeek（差距小） |
| tnscui    | 0.7594       | **0.7656** | LLaMA         |


DeepSeek 在 2/3 数据集上 IoU 更高，与论文 Table 2 趋势大致一致。

### 7.3 U_Net + LLM vs U_Net baseline（论文 Table 1 扩展，§14）


| 对比项           | U_Net baseline | U_Net + DeepSeek      | U_Net + LLaMA     |
| ------------- | -------------- | --------------------- | ----------------- |
| BUSI test IoU | 0.6734         | **0.6824** (+0.90 pp) | 0.6552 (−1.82 pp) |
| BUSI test F1  | 0.6127         | **0.6523** (+3.96 pp) | 0.6232 (+1.05 pp) |


- **DeepSeek**：test IoU / F1 均高于 U_Net baseline，**符合**论文「UNet+LLM > UNet」方向。
- **LLaMA**：test IoU 略低于 baseline，F1 略高；LLM 增益不稳定，与 CMUNeXt 系列在 BUSI 上的观察一致（DeepSeek 有效、LLaMA 偏弱）。
- U_Net-LLM（DeepSeek）IoU 0.6824，仍低于同数据集 CMUNeXt + DeepSeek（0.6889），说明 backbone 结构仍有影响。

### 7.4 CMUNeXt 系列 vs method 基线（论文 Table 1 横向对比）


| 数据集       | 最优 CMUNeXt 变体      | IoU    | 最优 method 基线 | IoU    | CMUNeXt 系列是否领先  |
| --------- | ------------------ | ------ | ------------ | ------ | --------------- |
| BUSI      | CMUNeXt + DeepSeek | 0.6889 | U_Net        | 0.6734 | **是**（+1.55 pp） |
| KvasirSEG | CMUNeXt (baseline) | 0.8311 | U_Net        | 0.8175 | **是**（+1.36 pp） |
| tnscui    | CMUNeXt + LLaMA    | 0.7656 | TransUnet    | 0.7778 | **否**（-1.22 pp） |


综合观察：

- **BUSI**：CMUNeXt + DeepSeek 为全模型最优，LLM 带来可辨识增益，也超过 U_Net 等基线。
- **KvasirSEG**：CMUNeXt baseline 最强，但 LLM 变体均不如 baseline；U_Net 为 method 中最优。说明在该数据集上 LLM 嵌入反而有负面影响。
- **tnscui**：TransUnet 全模型最优；CMUNeXt 系列整体与 U_Net 接近，LLM 仅带来微弱提升（LLaMA +0.13 pp vs baseline）。

### 7.5 可能影响因素

1. **训练轮数**：本实验 100 epoch vs 源码/论文 300 epoch（见 §4.2），LLM 分支可能未充分收敛。
2. **超参统一化**：全部模型使用相同 SGD + BCEDiceLoss，与论文原始各方法独立调参设定不同。
3. **单次实验**：seed=41，未做多 seed 平均，结果存在随机波动。
4. **数据集特性**：BUSI 样本少（624 train），KvasirSEG 病灶形态相对规整，tnscui 样本多且 TransUnet 的 ViT 结构可能更适配。

### 7.6 实验过程问题与解决


| 问题                               | 原因                                 | 解决方案                              |
| -------------------------------- | ---------------------------------- | --------------------------------- |
| 无卡模式训练被 `Killed`                 | CPU 内存不足                           | 加 GPU 检测，无卡时提前退出                  |
| LLaMA 下载 403                     | HuggingFace gated 模型               | 改用 ModelScope 下载 Llama-3.2-1B     |
| LLaMA `index 17 is out of range` | 1B 模型仅 16 层                        | 改用 `layer=14`                     |
| method 与 LLM4Seg 指标不一致           | 各自独立实现                             | 新建 `experiments/` 统一框架            |
| eval 时 LLM 加载两次                  | `build_cmunext_llm` 实现问题           | 不影响指标，仅多占显存                       |
| TransUnet_tnscui 首次失败            | 在 `(base)` 环境运行，缺 `ml_collections` | 切换 `conda activate llm4seg` 后重跑成功 |
| `U_Net_tnscui` 首次中断              | 手动停止（epoch 70/100）                 | 不支持断点续训，从头重跑完成                    |


---

## 8. 结论

本实验在 **NVIDIA RTX 4090（24GB）** 上，于 BUSI、KvasirSEG、tnscui 三个数据集以统一框架完成了 **18 组**主实验（CMUNeXt 系列 9 组 + method 基线 9 组），并在 BUSI 上补充完成 **2 组** 300 epoch 复现、**2 组** U_Net-LLM 扩展（§14），主要结论如下：

1. **LLM 增益不稳定**：DeepSeek 在 BUSI 上有效，LLaMA 在 tnscui 上微弱有效，KvasirSEG 上 LLM 均不如 CMUNeXt baseline。
2. **DeepSeek vs LLaMA**：DeepSeek 在 2/3 数据集 IoU 更高，与论文 Table 2 趋势基本一致。
3. **与 method 基线对比**：CMUNeXt 系列在 BUSI、KvasirSEG 上整体领先或持平；tnscui 上 TransUnet 最优，CMUNeXt 系列未占据优势。
4. **与论文差距**：受 100 epoch（vs 300）、单次 seed、超参统一化等因素影响，部分结论仅为**趋势性复现**，数值不宜与原文直接逐项对齐。
5. **U_Net-LLM 扩展（§14）**：在 BUSI 上，U_Net + DeepSeek 超过 U_Net baseline（IoU +0.90 pp），验证了论文 Table 1 中 UNet+LLM 子项；LLaMA 版 IoU 未超 baseline。

---

## 9. 结果文件索引

```
/home/Final/results/                ← 100 epoch 主实验
├── all_results.csv                 ← 20 行汇总（含 U_Net-LLM × 2）
├── CMUNeXt_{BUSI,KvasirSEG,tnscui}/
├── CMUNeXt-LLM-Deepseek_{BUSI,KvasirSEG,tnscui}/
│   └── CMUNeXt-LLM-Deepseek_BUSI/failure_analysis/   ← §12 失败案例分析
│       ├── failure_analysis.json
│       └── figures/worst_01_*.png … worst_10_*.png
├── CMUNeXt-LLM-Llama_{BUSI,KvasirSEG,tnscui}/
├── U_Net_{BUSI,KvasirSEG,tnscui}/
├── U_Net-LLM-Deepseek_BUSI/        ← §14 U_Net-LLM 扩展
├── U_Net-LLM-Llama_BUSI/
├── UNetpp_{BUSI,KvasirSEG,tnscui}/
└── TransUnet_{BUSI,KvasirSEG,tnscui}/

/home/Final/results_300ep/          ← 300 epoch 补充复现（仅 BUSI）
├── all_results.csv                 ← 2 行汇总
├── CMUNeXt_BUSI/
└── CMUNeXt-LLM-Llama_BUSI/

/home/Final/results_improvement/    ← §13 EMCAD 双顺序改进（BUSI）
├── all_results.csv                 ← 2 行汇总
├── CMUNeXt-LLM-AttnPost-Deepseek_BUSI/
│   └── failure_analysis/           ← 可选失败分析
└── CMUNeXt-LLM-AttnPre-Deepseek_BUSI/
    └── failure_analysis/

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


| 序号  | 任务                                     | 状态                        |
| --- | -------------------------------------- | ------------------------- |
| 1   | CMUNeXt / CMUNeXt-LLM × 3 数据集          | **已完成**                   |
| 2   | U_Net / UNetpp / TransUnet × 3 数据集     | **已完成**                   |
| 3   | `all_results.csv` 汇总                   | **已完成**（20 行，含 U_Net-LLM） |
| 4   | 实验报告                                   | **已完成**                   |
| 5   | U_Net-LLM（论文 Table 1 扩展，可选）            | **已完成**（§14）              |
| 6   | 多 seed 平均（提升结论可靠性）                     | 未做                        |
| 7   | 300 epoch 对照实验（BUSI，CMUNeXt + LLaMA）   | **已完成**（§11）              |
| 8   | BUSI 失败案例分析（CMUNeXt + DeepSeek，Top 10） | **已完成**（§12）              |
| 9   | EMCAD 双顺序改进（AttnPost / AttnPre × BUSI） | **已完成**（§13）              |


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


| 模型              | 100 epoch（`results/`） | 300 epoch（`results_300ep/`） | Δ IoU   |
| --------------- | --------------------- | --------------------------- | ------- |
| CMUNeXt         | 0.6700 / 0.6379       | **0.6893** / **0.6749**     | +0.0193 |
| CMUNeXt + LLaMA | 0.6636 / 0.6470       | 0.6876 / 0.6458             | +0.0240 |


汇总文件：`results_300ep/all_results.csv`（2 行）。

### 11.4 val 集最优 checkpoint


| 实验目录                          | best epoch | val IoU | val F1 | 训练轮数 |
| ----------------------------- | ---------- | ------- | ------ | ---- |
| CMUNeXt_BUSI（300ep）           | 102        | 0.7123  | 0.6474 | 300  |
| CMUNeXt-LLM-Llama_BUSI（300ep） | 168        | 0.7158  | 0.6419 | 300  |


### 11.5 分析与讨论

1. **epoch 对齐**：本补充实验在 BUSI 上按 LLM4Seg 源码设定训练 300 epoch，满足作业「按原文设定复现」的要求；主实验 100 epoch 结果保留于 `results/`，未被覆盖。
2. **300 vs 100 epoch**：两组模型在 300 epoch 下 test IoU 均高于 100 epoch（baseline +1.93 pp，LLaMA +2.40 pp），说明 BUSI 上 100 epoch 可能尚未充分收敛。
3. **LLM vs baseline（300 epoch）**：CMUNeXt baseline（0.6893）仍略高于 CMUNeXt + LLaMA（0.6876），**LLaMA 在 300 epoch 下仍未超过 baseline**；与 100 epoch 结论一致。
4. **横向参照**：100 epoch 下 BUSI 最优 CMUNeXt 变体为 CMUNeXt + DeepSeek（0.6889）；300 epoch baseline（0.6893）与之接近，进一步训练主要提升的是 baseline 本身。

---

## 12. 问题发现与分析（BUSI + CMUNeXt + DeepSeek）

> 对应作业第 3 部分。分析对象为本实验 BUSI test 集上 IoU 最高的 CMUNeXt + DeepSeek 模型（`results/CMUNeXt-LLM-Deepseek_BUSI/best.pth`，test IoU = 0.6889）。改进策略由作者另行撰写，本节不涉及。

### 12.1 分析方法

- **模型**：CMUNeXt + DeepSeek（layer 27，100 epoch）
- **数据**：BUSI test 集，共 78 张（benign 43 / malignant 21 / normal 14）
- **指标**：逐样本 IoU、F1；按 IoU 升序取 **Bottom 10**
- **可视化**：每张样本输出四联图（原图 / GT / 预测 / 叠加，红=GT、绿=Pred、黄=重叠）
- **补充对比**：同一样本在 CMUNeXt baseline 上的 IoU；对 Top 10 做高斯噪声与亮度扰动鲁棒性测试
- **脚本与结果**：`experiments/analyze_failures.py` → `results/CMUNeXt-LLM-Deepseek_BUSI/failure_analysis/`

```bash
MPLBACKEND=Agg python experiments/analyze_failures.py \
  --ckpt results/CMUNeXt-LLM-Deepseek_BUSI/best.pth \
  --llm_mode deepseek \
  --compare_ckpt results/CMUNeXt_BUSI/best.pth \
  --compare_model CMUNeXt \
  --robustness --gpu 0
```

### 12.2 Top 10 失败样本概览

逐样本平均 IoU = **0.6686**（与整集 batch 评估 0.6889 接近）。Bottom 10 的 IoU 为：

**[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.2128]**

其中 **9/10 样本 IoU 为 0**，说明最差样本并非「略差」，而是完全失败或严重错位。


| 排名  | 样本              | 类别        | IoU    | F1     | 失败类型       | baseline IoU |
| --- | --------------- | --------- | ------ | ------ | ---------- | ------------ |
| 1   | benign (116)    | benign    | 0.0000 | 0.0000 | 完全漏检（小病灶）  | 0.0000       |
| 2   | benign (212)    | benign    | 0.0000 | 0.0000 | 完全漏检（中等病灶） | 0.0000       |
| 3   | benign (407)    | benign    | 0.0000 | 0.0000 | 目标错位（大病灶）  | 0.0031       |
| 4   | normal (113)    | normal    | 0.0000 | 0.1151 | 假阳性        | 0.0000       |
| 5   | normal (122)    | normal    | 0.0000 | 0.0124 | 假阳性        | 0.0000       |
| 6   | normal (25)     | normal    | 0.0000 | 0.0127 | 假阳性        | 0.0000       |
| 7   | normal (38)     | normal    | 0.0000 | 0.0339 | 假阳性        | **1.0000**   |
| 8   | normal (77)     | normal    | 0.0000 | 0.0358 | 假阳性        | 0.0000       |
| 9   | normal (85)     | normal    | 0.0000 | 0.0470 | 假阳性        | **1.0000**   |
| 10  | malignant (107) | malignant | 0.2128 | 0.3510 | 边界欠分割      | 0.0896       |


**类别分布对比：**


|           | test 全集 (78) | Top 10 最差   |
| --------- | ------------ | ----------- |
| benign    | 43 (55%)     | 3 (30%)     |
| malignant | 21 (27%)     | 1 (10%)     |
| normal    | 14 (18%)     | **6 (60%)** |


normal 样本仅占 test 集 18%，却占 Top 10 的 60%，是失败案例最集中的来源。

**失败模式统计（Top 10）：**


| 模式                         | 数量  | 含义             |
| -------------------------- | --- | -------------- |
| over_segmentation（过分割/假阳性） | 6   | GT 为空或预测远大于 GT |
| under_segmentation（欠分割/漏检） | 3   | 预测为空或远小于 GT    |
| boundary_error（边界偏差）       | 1   | 有重叠但边界严重不准     |


可视化图保存在 `failure_analysis/figures/worst_01_*.png` … `worst_10_*.png`。

### 12.3 失败模式一：normal 样本假阳性（6/10）

**现象：** GT 为全黑（无病灶），模型却在组织暗区、阴影或纹理复杂处预测出白色 mask，IoU 恒为 0。

**代表样本：**

- **normal (113)**：预测区域约占图幅 6.1%，叠加在右侧低回声阴影区。
- **normal (122)、normal (25)**：小点状假阳性（预测面积 0.6% 左右），对应图中小暗斑。
- **normal (38)、normal (85)**：较大假阳性块；baseline 在这两张上 IoU = **1.0**（正确输出空 mask），DeepSeek 反而产生误检——**LLM 分支在此引入了额外假阳性**。
- **normal (77)**：假阳性落在右下低回声区；baseline 同样失败（IoU = 0）。

**可能原因（结合超声成像特点）：**

1. BUSI 中 normal 与 benign/malignant 共用同一分割框架，模型倾向于「见到暗区就分割」，缺乏「无病灶」的显式约束。
2. 超声固有的 **后方声影、侧方阴影** 与 **低回声脂肪/腺体** 在灰度上与病灶相似，CNN+LLM 难以仅凭纹理区分。
3. BCEDiceLoss 在 GT 为空的 normal 样本上梯度信号弱，模型未充分学习抑制背景误激活。

### 12.4 失败模式二：benign 样本漏检与错位（3/10）

**#1 benign (116) — 小病灶完全漏检**

- GT 面积仅占 1.2%（792 px），预测为空。
- 病灶体积小、边界与周围组织对比度低，模型未激活任何前景像素。
- baseline 同样 IoU = 0，属于 **样本固有难度**，非 LLM 特有。

**#2 benign (212) — 中等病灶完全漏检**

- GT 面积 8.5%（5553 px），形态呈横向椭圆，预测仍为空。
- 病灶尺寸并不小，说明问题不仅是「目标太小」，而是 **回声特征与背景混淆** 导致模型完全未响应。
- baseline IoU = 0，同为固有难度。

**#3 benign (407) — 大病灶目标错位**

- GT 为下方大低回声区（占 35.8%），模型却在 **左上方小暗区** 产生预测（仅占 1.6%），IoU = 0。
- 图内存在多个低回声结构（大病灶 + 上方小结构），模型 **锁定了错误目标**。
- baseline IoU 仅 0.0031，同样严重失败；DeepSeek 未改善此类多目标混淆。

### 12.5 失败模式三：malignant 边界欠分割（#10）

**malignant (107) — Top 10 中唯一 IoU > 0 的样本**

- IoU = **0.2128**，F1 = 0.3510；GT 为横向不规则恶性病灶，预测区域偏小且偏竖直。
- 叠加图显示：大量 GT 区域（红色）未被覆盖，存在明显 **欠分割**；预测底部略有假阳性（绿色）。
- 与 baseline（IoU = 0.0896）相比，DeepSeek **略好**（+12.3 pp），说明 LLM 对复杂恶性边界有一定帮助，但仍远未达标。
- 恶性病灶边界 **分叶、毛刺** 在超声中常不清晰，256×256 下采样进一步损失细节。

### 12.6 跨模型对比（DeepSeek vs CMUNeXt baseline）


| 对比维度                       | 观察                                                       |
| -------------------------- | -------------------------------------------------------- |
| Top 10 中 baseline 同样 IoU=0 | 7/10 样本两者均完全失败 → 多数为难样本，非 LLM 独有                         |
| normal (38)、normal (85)    | baseline IoU=1.0，DeepSeek IoU=0 → **LLM 使 normal 假阳性恶化** |
| benign (407)               | 两者均 ≈0，LLM 未带来增益                                         |
| malignant (107)            | DeepSeek 0.2128 > baseline 0.0896 → LLM 在复杂恶性边界上略优       |


**小结：** LLM 并未系统性解决最难样本；在 normal 假阳性上甚至劣于 baseline，与 §7.1 中「LLM 增益不稳定」的结论一致。

### 12.7 鲁棒性补充测试

对 Top 10 施加 **高斯噪声**（var 20–40）与 **亮度/对比度 ±20%** 扰动，观察 IoU 变化：


| 样本                 | clean IoU | 噪声 ΔIoU | 亮度 ΔIoU     | 说明                                   |
| ------------------ | --------- | ------- | ----------- | ------------------------------------ |
| benign (116)~(212) | 0         | 0       | 0           | 完全失败，扰动无影响                           |
| benign (407)       | 0         | 0       | 0           | 同上                                   |
| normal (113)~(85)  | 0         | 0       | 0           | 假阳性稳定存在，扰动未消除                        |
| malignant (107)    | 0.2128    | −0.0081 | **+0.2606** | 亮度扰动后 IoU 升至 0.47，说明预测对 **强度分布高度敏感** |


**鲁棒性结论：**

1. 9 个 IoU=0 的样本在噪声/亮度扰动下 **仍为 0**，失败模式稳定，非偶然波动。
2. malignant (107) 对亮度扰动异常敏感（IoU 0.21 → 0.47），提示模型可能依赖 **绝对灰度阈值** 而非稳定边界特征，泛化性存疑。
3. 整体而言，模型在成像质量变化下的表现 **不够鲁棒**，尤其 normal 假阳性不会因轻微扰动而自行消失。

### 12.8 综合问题归纳

结合 Top 10 可视化与上述分析，CMUNeXt + DeepSeek 在 BUSI 上的主要问题可归纳为：

1. **normal 样本假阳性突出**：占最差样本 60%，部分 case 上 LLM 劣于 baseline，是拉低整体 IoU 的重要因素之一。
2. **小/中尺寸 benign 完全漏检**：回声对比度低时模型「零响应」，与病灶大小无简单对应关系。
3. **多低回声结构时的目标混淆**：大图内存在多个暗区时，模型易锁定错误区域。
4. **恶性病灶边界欠分割**：不规则边界难以精确覆盖，LLM 仅带来有限改善。
5. **对成像参数敏感**：亮度变化可显著改变预测，鲁棒性不足。

上述问题与 BUSI 超声数据 **类间灰度重叠大、normal 样本无显式负样本学习、分辨率有限** 等固有难点相符；亦解释为何 §5 中 DeepSeek 虽为 BUSI 最优（0.6889），但与 U_Net（0.6734）差距仅 1.55 pp——**最难样本上两类模型均大量失效**。

---

## 13. 改进提案：EMCAD 注意力（双顺序消融）

> 对应作业 §4。原文 `[LLM4Seg/network/](Final/LLM4Seg/network/)` **未修改**；改进代码在 `[experiments/models/cmunext_llm_attn.py](Final/experiments/models/cmunext_llm_attn.py)`，结果目录 `[results_improvement/](Final/results_improvement/)`（与 `results/` 隔离）。

### 13.1 动机（对应 §12）


| §12 问题             | 改进思路                            |
| ------------------ | ------------------------------- |
| normal 假阳性（6/10）   | SAB 抑制空间误激活；Pre-LLM 顺序在 LLM 前降噪 |
| benign 漏检/错位（3/10） | CAB 强化病灶相关通道                    |
| 恶性边界欠分割（1/10）      | Post-LLM 顺序在语义增强后 refine 瓶颈特征   |


为对比插入顺序影响，实现 **AttnPost**（LLM → EMCAD）与 **AttnPre**（EMCAD → LLM）两个变体。

### 13.2 实现说明

**EMCAD 结构**（CAB + SAB，输出 `x * CAB(x) * SAB(x)`）：

- **CAB**：通道注意力（AdaptiveAvg/MaxPool + 1×1 conv）
- **SAB**：空间注意力（通道维 avg/max concat + 7×7 conv）

**数据流：**

```
AttnPost: encoder5 → llm4seg → EMCAD(256) → decoder
AttnPre:  encoder5 → EMCAD(256) → llm4seg → decoder
```

**注册模型名：**


| 模型                     | attn_position | 结果目录                                                      |
| ---------------------- | ------------- | --------------------------------------------------------- |
| `CMUNeXt-LLM-AttnPost` | post          | `results_improvement/CMUNeXt-LLM-AttnPost-Deepseek_BUSI/` |
| `CMUNeXt-LLM-AttnPre`  | pre           | `results_improvement/CMUNeXt-LLM-AttnPre-Deepseek_BUSI/`  |


**训练设定**（与 baseline 对称）：BUSI，100 epoch，seed=41，SGD lr=0.01，batch=8，256×256，BCEDiceLoss，DeepSeek layer 27，**从头训练**（含 EMCAD 随机初始化）。

### 13.3 运行命令

```bash
conda activate llm4seg
cd /home/Final

# 一键：AttnPost + AttnPre 各 train + test eval + 汇总 CSV
bash experiments/scripts/run_improvement_busi.sh

# 可选：两变体 failure analysis（对比 baseline Top10）
bash experiments/scripts/run_improvement_failure_analysis.sh
```

单变体手动示例：

```bash
RESULTS=/home/Final/results_improvement

python experiments/train.py --model CMUNeXt-LLM-AttnPost --dataset BUSI \
  --llm_mode deepseek --epochs 100 --results_root $RESULTS --gpu 0
python experiments/eval.py --model CMUNeXt-LLM-AttnPost --dataset BUSI \
  --llm_mode deepseek \
  --ckpt $RESULTS/CMUNeXt-LLM-AttnPost-Deepseek_BUSI/best.pth \
  --results_root $RESULTS --split test --gpu 0
```

### 13.4 实验对比表


| 模型                           | 插入顺序              | best epoch | val IoU    | val F1 | test IoU   | test F1    | Δ IoU vs baseline |
| ---------------------------- | ----------------- | ---------- | ---------- | ------ | ---------- | ---------- | ----------------- |
| CMUNeXt + DeepSeek（baseline） | 无 EMCAD           | 91         | 0.6797     | 0.6712 | **0.6889** | **0.6641** | —                 |
| + EMCAD **AttnPost**         | LLM → EMCAD → dec | 98         | 0.6779     | 0.6553 | 0.6841     | 0.6550     | **−0.48 pp**      |
| + EMCAD **AttnPre**          | EMCAD → LLM → dec | 99         | **0.7092** | 0.6597 | **0.6958** | 0.6514     | **+0.69 pp**      |


汇总文件：`results_improvement/all_results.csv`（2 行）。

**整体结论：**

- **AttnPre** 在 test IoU 上 **唯一超过 baseline**（0.6958 vs 0.6889，+0.69 pp），val IoU 亦最高（0.7092）。
- **AttnPost** test IoU 略低于 baseline（−0.48 pp），与「LLM 后再 refine」在本设定下未带来增益一致。
- 两变体 test F1 均略低于 baseline（0.6550 / 0.6514 vs 0.6641），说明 EMCAD 对 **精确率–召回率平衡** 的改善有限，IoU 与 F1 结论不完全一致。

### 13.5 顺序消融与结果分析

#### 13.5.1 IoU：Pre 优于 Post，且 Pre 略超 baseline


| 对比                   | 观察                                                 |
| -------------------- | -------------------------------------------------- |
| AttnPre vs baseline  | test IoU +0.69 pp；val IoU 0.7092 > baseline 0.6797 |
| AttnPost vs baseline | test IoU −0.48 pp；与 baseline 基本持平偏劣                |
| AttnPre vs AttnPost  | Pre 高 +1.17 pp（test），与 §12 假设「LLM 前降噪有利于整体分割」部分一致  |


**可能原因：**

1. **Pre-LLM**：EMCAD 在送入冻结 LLM 前抑制背景暗区激活，减少 normal 假阳性来源，LLM 处理的特征更「干净」，整体 IoU 提升。
2. **Post-LLM**：LLM 已输出的语义特征中若含误激活，后置 EMCAD 需「纠正」LLM 错误，难度更大；且 100 epoch 内 EMCAD 与已收敛的 LLM 输出统计未必充分适配。
3. **额外参数**：两变体均从头训练，EMCAD 随机初始化需与 backbone+LLM 同步收敛，Pre 顺序可能更易与 encoder 特征联合学习。

#### 13.5.2 失败案例分析（Top 10，对比 §12）

已对两变体运行 `analyze_failures.py`（对比 baseline checkpoint），Worst 10 IoU 尾部：


| 模型            | Worst 10 IoU（升序尾部） | Top10 中 normal | Top10 中 benign | Top10 中 malignant |
| ------------- | ------------------ | -------------- | -------------- | ----------------- |
| Baseline（§12） | …0.0000×9, 0.2128  | **6/10**       | 3/10           | 1/10              |
| AttnPost      | …0.0000×8, 0.0678  | **6/10**       | 3/10           | 1/10              |
| AttnPre       | …0.0000×8, 0.0812  | **5/10**       | 4/10           | 1/10              |


**解读：**

1. **normal 假阳性**：AttnPre 将 Top10 中 normal 从 6 降至 **5**，与 Pre-LLM 抑制背景误激活的动机一致；AttnPost 仍为 6，未改善。
2. **完全失败样本（IoU=0）**：baseline 9 个 → 两变体均为 **8 个**，略有减少但 hardest cases 仍存在（如 `benign (116)`、`benign (212)` 等三例 benign 漏检仍在 Top10）。
3. **malignant (107)**：baseline IoU 0.2128 → AttnPost **0.0678**（更差）→ AttnPre 未进 Top10（该样本相对改善）。Post-LLM 对复杂恶性边界 **未带来** §12 预期的 refine 效果。
4. **AttnPre Top10 #10** 变为 `benign (32)`（IoU 0.0812），baseline 上该样本 IoU 为 0.5663，说明 EMCAD-Pre 在部分 benign 上反而退化——整体 IoU 提升来自「多数样本小幅改善」，而非所有难样本统一变好。

#### 13.5.3 综合结论（§4 结果分析）


| 维度            | 结论                                                                      |
| ------------- | ----------------------------------------------------------------------- |
| 是否超越 baseline | **仅 AttnPre 在 test IoU 上略超**（+0.69 pp）；AttnPost 略低                      |
| 改进是否有效        | **部分有效**：EMCAD + Pre-LLM 顺序在 BUSI 上带来可辨识 IoU 增益，且 val IoU 提升更明显（0.7092） |
| 与 §12 动机对齐度   | Pre 降低 normal FP（6→5）与假设一致；benign 完全漏检、Post 对恶性边界未解决                    |
| 为何 F1 未同步提升   | BCEDiceLoss 未针对 FP/FN 单独加权；EMCAD 可能扩大或缩小预测区域，影响 precision-recall 权衡     |
| 工程结论          | **推荐顺序：EMCAD → LLM（AttnPre）**；Post-LLM 在本实验设定下不推荐                       |


> 改进策略的详细论述与后续工作由作者自行补充。

### 13.6 失败分析文件索引

```
results_improvement/CMUNeXt-LLM-AttnPost-Deepseek_BUSI/failure_analysis/
results_improvement/CMUNeXt-LLM-AttnPre-Deepseek_BUSI/failure_analysis/
```

### 13.7 代码与脚本索引

```
experiments/models/cmunext_llm_attn.py          # CAB/SAB/EMCAD + wrapper
experiments/models/__init__.py                  # 注册 AttnPost / AttnPre
experiments/common/config.py                    # result_dir 命名
experiments/scripts/run_improvement_busi.sh     # 主实验脚本
experiments/scripts/run_improvement_failure_analysis.sh  # 可选失败分析
results_improvement/                            # 改进实验输出（已完成）
    ├── CMUNeXt-LLM-AttnPost-Deepseek_BUSI/
    ├── CMUNeXt-LLM-AttnPre-Deepseek_BUSI/
    └── all_results.csv
```

---

## 14. 扩展实验：U_Net-LLM（论文 Table 1，UNet + LLM）

### 14.1 背景与动机

论文 Table 1 除 CMUNeXt 系列外，还报告了 **UNet+LLM > UNet baseline**。原仓库 `method/` 仅有 U_Net 基线，无 LLM 接入实现。按 `[UNIFICATION_PLAN.md](UNIFICATION_PLAN.md)` 方案 B，在 `experiments/` 下**新建** `U_Net-LLM`（**不修改** `method/U_Net/` 与 `LLM4Seg/` 源码），在 U-Net bottleneck 处接入 `LLM4Seg` 模块，与 CMUNeXt-LLM 插入位置一致（encoder 最深层输出后、decoder 之前）。

### 14.2 模型设计


| 项目                | U_Net baseline                       | U_Net-LLM                                 |
| ----------------- | ------------------------------------ | ----------------------------------------- |
| Backbone          | 标准 U-Net（`method/U_Net`）             | 同上 + bottleneck 后接 LLM4Seg                |
| Bottleneck 特征     | 1024 × 16 × 16                       | 1024 × 16 × 16                            |
| LLM4Seg `channel` | —                                    | **1024**（CMUNeXt-LLM 为 256）               |
| 实现文件              | `experiments/models/__init__.py` 薄封装 | `**experiments/models/u_net_llm.py`**（新建） |


```mermaid
flowchart LR
    Input["Input 3x256x256"] --> Enc["U_Net Encoder"]
    Enc --> X5["x5: 1024x16x16"]
    X5 --> LLM["LLM4Seg"]
    LLM --> Dec["U_Net Decoder"]
    Dec --> Out["Mask 1x256x256"]
```



### 14.3 实验设置


| 参数         | 值                | 说明                                                                  |
| ---------- | ---------------- | ------------------------------------------------------------------- |
| 数据集        | **BUSI**（首轮验证）   | 与计划一致；KvasirSEG / tnscui 未跑                                         |
| LLM        | DeepSeek + LLaMA | 各 1 组                                                               |
| epoch      | 100              | 与主实验一致                                                              |
| batch size | **4**            | bottleneck 1024 通道，adapter 显存约为 CMUNeXt-LLM 的 4 倍；主实验 batch=8 会 OOM |
| 其余超参       | 同 §4.2           | SGD、BCEDiceLoss、val IoU 选模                                          |


### 14.4 test 集结果（已完成）


| 模型                   | test IoU   | test F1    | vs U_Net IoU |
| -------------------- | ---------- | ---------- | ------------ |
| U_Net（baseline）      | 0.6734     | 0.6127     | —            |
| **U_Net + DeepSeek** | **0.6824** | **0.6523** | **+0.90 pp** |
| U_Net + LLaMA        | 0.6552     | 0.6232     | −1.82 pp     |


**val 最优 checkpoint：**


| 实验目录                    | best epoch | val IoU | val F1 |
| ----------------------- | ---------- | ------- | ------ |
| U_Net-LLM-Deepseek_BUSI | 93         | 0.6525  | 0.6342 |
| U_Net-LLM-Llama_BUSI    | 85         | 0.6496  | 0.6152 |


### 14.5 结论

1. **DeepSeek 版符合论文方向**：U_Net + DeepSeek 在 BUSI 上 test IoU / F1 均超过 U_Net baseline，复现了 Table 1「UNet+LLM > UNet」子项。
2. **LLaMA 版 IoU 未超 baseline**：与 CMUNeXt + LLaMA 在 BUSI 上弱于 baseline 的现象一致。
3. **仍逊于 CMUNeXt + DeepSeek**：U_Net-LLM-Deepseek（0.6824）< CMUNeXt-LLM-Deepseek（0.6889），说明轻量 CMUNeXt backbone 在该设定下仍略优。
4. **batch size 差异**：U_Net-LLM 使用 batch=4（CMUNeXt-LLM 为 8），横向对比时需注意有效 batch 对收敛的影响。

### 14.6 运行命令

```bash
conda activate llm4seg
cd /home/Final

# 一键：BUSI × DeepSeek + LLaMA（100 epoch）
bash experiments/scripts/run_unet_llm_busi.sh

# 或单组
python experiments/train.py --model U_Net-LLM --dataset BUSI \
  --llm_mode deepseek --epochs 100 --batch_size 4 --gpu 0
python experiments/eval.py --model U_Net-LLM --dataset BUSI \
  --llm_mode deepseek --ckpt results/U_Net-LLM-Deepseek_BUSI/best.pth \
  --split test --gpu 0
```

### 14.7 代码与结果索引

```
experiments/models/u_net_llm.py              # U_Net_LLM 类 + build_u_net_llm()
experiments/models/__init__.py               # 注册 U_Net-LLM
experiments/scripts/run_unet_llm_busi.sh     # BUSI 双 LLM 训练脚本
results/U_Net-LLM-Deepseek_BUSI/
results/U_Net-LLM-Llama_BUSI/
results/run_unet_llm_busi.log                # 完整训练日志
```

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

# U_Net-LLM 扩展（BUSI × DeepSeek + LLaMA，见 §14）
bash experiments/scripts/run_unet_llm_busi.sh

# BUSI 300 epoch 补充复现（结果在 results_300ep/，见 §11）
bash experiments/scripts/run_busi_300ep.sh

# BUSI 失败案例分析（见 §12）
MPLBACKEND=Agg python experiments/analyze_failures.py \
  --ckpt results/CMUNeXt-LLM-Deepseek_BUSI/best.pth \
  --llm_mode deepseek \
  --compare_ckpt results/CMUNeXt_BUSI/best.pth \
  --compare_model CMUNeXt \
  --robustness --gpu 0

# §13 EMCAD 改进实验（结果在 results_improvement/）
bash experiments/scripts/run_improvement_busi.sh
bash experiments/scripts/run_improvement_failure_analysis.sh  # 可选
```

