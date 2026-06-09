# 实验框架统一方案（method + LLM4Seg）

> 目标：把 `method/`（你的 U_Net / UNetpp / TransUnet）和 `LLM4Seg/`（论文 CMUNeXt / CMUNeXt-LLM）**合并成一套可复现、可对比的实验框架**。  
> 原则：**数据以 method 格式为准**；**指标以论文为准（IoU + F1）**；原有目录保留作参考，新代码写入 `experiments/`。

---

## 目录

1. [现状问题诊断](#1-现状问题诊断)
2. [统一后的目标架构](#2-统一后的目标架构)
3. [数据层设计（以 method 为准）](#3-数据层设计以-method-为准)
4. [指标层设计（IoU + F1）](#4-指标层设计iou--f1)
5. [训练与评估统一接口](#5-训练与评估统一接口)
6. [模型注册表](#6-模型注册表)
7. [目录结构规划](#7-目录结构规划)
8. [分阶段实施步骤](#8-分阶段实施步骤)
9. [需要你确认的问题](#9-需要你确认的问题)
10. [统一后的命令示例（预览）](#10-统一后的命令示例预览)

---

## 1. 现状问题诊断

### 1.1 两套代码各自独立

| 维度 | `method/`（你的） | `LLM4Seg/`（论文） |
|------|-------------------|---------------------|
| 数据目录 | `{root}/{split}/image/` + `{split}/mask/` | `{base}/images/` + `{base}/masks/0/` |
| 样本索引 | **扫目录**（不用 txt） | **txt 列表**（train/val 各一个文件） |
| 输入尺寸 | 352 | 256 |
| 归一化 | ImageNet mean/std | 像素 /255 |
| 增强 | torchvision（旋转/翻转） | albumentations |
| 损失函数 | `structure_loss` | `BCEDiceLoss` |
| 优化器 | AdamW, lr=1e-4 | SGD, lr=0.01 |
| 训练轮数 | 99 轮（`range(1,100)`） | 300 轮 |
| 选最优模型 | val **Dice** | val **IoU** |
| 测试脚本 | `test_2d_BIN.py` 单独跑 | **无 test 脚本**，只有训练时 val |
| 测试输出 | Dice + Jaccard(IoU)，**无 F1** | 训练 log 有 val IoU/F1，但无 test |

**结论：** 即使数值能跑出来，横向对比也不公平（数据管线、预处理、指标计算都不一致）。

### 1.2 数据读取的具体差异

**method 当前做法：**

```python
# train: 读取 data/BUSI/train/image/ 下全部文件
image_root = f"{train_path}/image/"
gt_root    = f"{train_path}/mask/"
# 不使用 data/BUSI/id/train.txt
```

**LLM4Seg 当前做法：**

```python
# 从 txt 读 case id，再拼路径
image = cv2.imread(f"{base_dir}/images/{case}.png")
label = cv2.imread(f"{base_dir}/masks/0/{case}.png")
```

**你的 `id/*.txt` 目前只有 LLM4Seg 预处理会用到，method 完全没用到。** 若 train 目录里有多余文件，method 和 LLM4Seg 读到的样本集可能不一致。

### 1.3 指标的具体差异

**method `train_2d_BIN.py` 内置 `get_metrics`：**

- 有 `iou`，但公式是 `inter / (union - inter)`，其中 `union = pred_sum + mask_sum`（不是标准 Jaccard 分母）
- 有 `recall` / `precision`，但 **test_2d_BIN.py 不输出 F1**
- test 里手写 Jaccard：`intersection / (input + target - intersection)`（这个是标准 IoU）

**LLM4Seg `metrics.py`：**

- IoU：`intersection / (output | target)`（标准）
- F1：`2 * SE * PC / (SE + PC)`，其中 SE=Recall，PC=Precision

**论文 Table 1/2 报的是 IoU 和 F1，应以 LLM4Seg 的计算方式为准，全部方法统一用同一套。**

### 1.4 其他已知代码问题

| 问题 | 位置 | 影响 |
|------|------|------|
| `--layer` 未传入模型 | `LLM4Seg/main.py` → `CMUNeXt.py` | Table 2 层数实验无效 |
| CMUNeXt_LLM 内 layer 写死 14 | `CMUNeXt.py:172` | 同上 |
| method 训练 99 轮非 100 轮 | `range(1, opt.epoch)` | 与论文 300 轮差距大 |
| method test 逐图 min-max 归一化 | `test_2d_BIN.py` | 与 train val 逻辑不一致 |
| `utils.py` 顶层 import medpy/SimpleITK 等 | 三个 method 的 utils | 装依赖过重，但 train 实际不用 |

---

## 2. 统一后的目标架构

```
                    ┌─────────────────────────────────┐
                    │   experiments/train.py          │
                    │   experiments/eval.py           │
                    │   experiments/collect_results.py│
                    └──────────────┬──────────────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          ▼                        ▼                        ▼
   experiments/common/      experiments/models/      results/
   ├── dataset.py           ├── unet.py                 ├── {model}_{dataset}/
   ├── metrics.py           ├── unetpp.py               │   ├── best.pth
   ├── losses.py            ├── transunet.py            │   ├── log.txt
   ├── trainer.py           ├── cmunext.py              │   └── test_metrics.json
   └── config.py            └── cmunext_llm.py
```

**核心思路：**

1. **一套 DataLoader** → 读 method 格式 + `id/*.txt` 控制样本
2. **一套 Metrics** → 所有模型输出 IoU + F1
3. **一套 Trainer** → 统一 train / val / test 流程
4. **模型只做薄封装** → 从现有 `method/` 和 `LLM4Seg/network/` import，不重写网络结构

---

## 3. 数据层设计（以 method 为准）

### 3.1 标准数据格式（不变）

```
/home/Final/data/{DATASET}/
├── train/image/*.png
├── train/mask/*.png
├── val/image/*.png
├── val/mask/*.png
├── test/image/*.png
├── test/mask/*.png
└── id/
    ├── train.txt    # 每行: xxx.png
    ├── val.txt
    └── test.txt
```

### 3.2 统一 Dataset 行为

新建 `experiments/common/dataset.py`：

```python
class SegDataset(Dataset):
  """
  root     = /home/Final/data/BUSI
  split    = train | val | test
  use_id   = True   # 默认 True：只加载 id/{split}.txt 里列出的样本
  img_size = 352    # 可配置
  augment  = True   # 仅 train 时
  """
```

**关键规则：**

| 规则 | 说明 |
|------|------|
| 路径 | `{root}/{split}/image/{fname}` 和 `{root}/{split}/mask/{fname}` |
| 索引 | 读取 `{root}/id/{split}.txt`，每行去掉空白；**以 txt 为准，不扫全目录** |
| 文件名 | txt 里可以有 `.png` 后缀，代码里统一处理 |
| 配对检查 | image 和 mask 必须同名且尺寸一致，缺失则报错 |
| 归一化 | **待你确认**（见 §9 问题 1） |

### 3.3 废弃 LLM4Seg 专用数据目录

统一后 **不再维护** `LLM4Seg/data/busi/images/` 那套扁平结构，也不再需要 `prepare_llm4seg_data.py` 软链接方案。

LLM4Seg 的 `MedicalDataSets` 保留在源码里不动，但实验入口改读 method 格式。

---

## 4. 指标层设计（IoU + F1）

### 4.1 统一指标定义（采用论文 / LLM4Seg 算法）

新建 `experiments/common/metrics.py`，从 `LLM4Seg/utils/metrics.py` 提取并简化：

```python
def compute_iou_f1(pred_logits, target, threshold=0.5) -> tuple[float, float]:
    """
    pred_logits: (B,1,H,W) 或 (B,H,W)，未经 sigmoid
    target:      (B,1,H,W)，0/1 浮点
  返回每张图 IoU、F1 的 batch 均值
    """
    # IoU  = |P ∩ G| / |P ∪ G|
    # F1   = 2 * Precision * Recall / (Precision + Recall)
```

**所有方法、所有阶段（train val / test）都用这一个函数。**

### 4.2 method 侧需要补什么

| 文件 | 现状 | 统一后 |
|------|------|--------|
| `train_2d_BIN.py` 内置 `get_metrics` | 有 iou 但公式不统一 | **废弃**，改用 `common/metrics.py` |
| `test_2d_BIN.py` | 只打 Dice + Jaccard | **废弃**，改用 `experiments/eval.py` |
| 训练 log | 打印 dice/iou/recall... | 改为打印 **val_IoU + val_F1** |
| 测试结果 | 无 F1 | `eval.py` 输出 **test_IoU + test_F1**，写入 JSON |

### 4.3 选最优 checkpoint 的指标

**建议统一用 val IoU 选最优**（与论文 LLM4Seg 一致）。  
若你希望保持 method 原习惯用 Dice，需在 §9 确认。

---

## 5. 训练与评估统一接口

### 5.1 统一配置文件

`experiments/configs/default.yaml`（或用 argparse，二选一）：

```yaml
data_root: /home/Final/data
datasets: [BUSI, KvasirSEG, tnscui]   # 你不跑 ISIC

# 全局默认（可被 per-model 覆盖）
img_size: 352          # 待确认
batch_size: 8
epochs: 100            # 待确认
lr: 1.0e-4
optimizer: AdamW
seed: 200

# 模型专属覆盖
model_overrides:
  CMUNeXt:
    img_size: 256
    lr: 0.01
    optimizer: SGD
    epochs: 300
  CMUNeXt-LLM:
    img_size: 256
    lr: 0.01
    optimizer: SGD
    epochs: 300
    llm_mode: deepseek   # llama | deepseek
    llm_layer: 27
```

### 5.2 统一训练入口

`experiments/train.py`：

```bash
python experiments/train.py \
  --model U_Net \
  --dataset BUSI \
  --gpu 0
```

内部流程：

```
1. 加载 config（全局 + model override）
2. 构建 SegDataset(train) + SegDataset(val)
3. 构建模型（从 models/ 注册表）
4. 训练循环：
   - forward → loss → backward
   - 每 epoch 在 val 上算 IoU + F1
   - val IoU 最高 → 保存 best.pth
5. log 写入 results/{model}_{dataset}/log.txt
```

### 5.3 统一评估入口

`experiments/eval.py`：

```bash
python experiments/eval.py \
  --model U_Net \
  --dataset BUSI \
  --ckpt results/U_Net_BUSI/best.pth \
  --split test
```

输出示例：

```json
{
  "model": "U_Net",
  "dataset": "BUSI",
  "split": "test",
  "IoU": 0.7234,
  "F1": 0.8012,
  "num_samples": 77
}
```

### 5.4 统一结果汇总

`experiments/collect_results.py`：

- 扫描 `results/*/test_metrics.json`
- 输出 `results/all_results.csv`

列：`Model, LLM, Dataset, IoU, F1, Epoch, Config`

---

## 6. 模型注册表

`experiments/models/__init__.py`：

```python
MODELS = {
    # method 原有网络（薄封装，直接 import 原文件）
    "U_Net":       lambda: U_Net(),
    "UNetpp":      lambda: NestedUNet(in_channel=3, out_channel=1),
    "TransUnet":   lambda: TransUnet(),

    # LLM4Seg 论文网络
    "CMUNeXt":     lambda: cmunext(),
    "CMUNeXt-LLM": lambda cfg: cmunext_llm(
        unfreeze=False, need_init=False,
        mode=cfg.llm_mode, layer=cfg.llm_layer  # 修复 layer 传递
    ),
}
```

**不新建网络结构，只解决：**

1. import 路径统一（`sys.path` 或相对 import）
2. CMUNeXt-LLM 的 `layer` / `mode` 正确传参
3. 输出张量形状一致：`(B, 1, H, W)` logits

### 6.1 损失函数策略

| 模型 | 损失 | 说明 |
|------|------|------|
| U_Net / UNetpp / TransUnet | `structure_loss` | 保持你原来的训练行为 |
| CMUNeXt / CMUNeXt-LLM | `BCEDiceLoss` | 保持论文原始行为 |

损失可以 per-model 配置，但 **评估指标必须统一**。

### 6.2 关于「UNet + LLM」

论文 Table 1 有 UNet+LLM 对比，但当前仓库**没有** UNet+LLM 实现。

可选方案（需你确认）：

- **方案 A**：只做 CMUNeXt vs CMUNeXt-LLM，UNet 系列只作 baseline（不做 UNet+LLM）
- **方案 B**：把 `LLM4Seg` 模块插入 U_Net encoder 输出，新建 `U_Net_LLM`（工作量较大）

---

## 7. 目录结构规划

```
/home/Final/
├── data/                          # 不变
├── method/                        # 保留原代码，不再直接跑 train_2d_BIN.py
├── LLM4Seg/                       # 保留原代码，不再直接跑 main.py
├── experiments/                   # 【新建】统一实验框架
│   ├── train.py
│   ├── eval.py
│   ├── collect_results.py
│   ├── configs/
│   │   └── default.yaml
│   ├── common/
│   │   ├── dataset.py             # 统一数据读取
│   │   ├── metrics.py             # 统一 IoU + F1
│   │   ├── losses.py              # structure_loss + BCEDiceLoss
│   │   ├── trainer.py             # 训练循环
│   │   └── utils.py               # seed, logger, checkpoint
│   └── models/
│       ├── __init__.py            # 模型注册表
│       ├── unet.py
│       ├── unetpp.py
│       ├── transunet.py
│       └── cmunext.py
├── results/                       # 统一输出
│   ├── U_Net_BUSI/
│   ├── CMUNeXt-LLM-DeepSeek_BUSI/
│   └── all_results.csv
├── EXPERIMENT_PLAN.md             # 旧 plan（将被本文件 supersede 部分章节）
└── UNIFICATION_PLAN.md            # 本文件
```

---

## 8. 分阶段实施步骤

### Phase 0：确认决策（你先回答 §9 的问题）

不写代码，先对齐：输入尺寸、epoch、增强、是否做 UNet+LLM 等。

### Phase 1：公共模块（1–2 天）

| 任务 | 产出 |
|------|------|
| `common/dataset.py` | 读 method 格式 + id/ txt，单元测试样本数与 id 一致 |
| `common/metrics.py` | IoU + F1，与 LLM4Seg 原版数值对齐验证 |
| `common/utils.py` | seed、日志、保存路径 |

**验证命令：**

```bash
python -c "
from experiments.common.dataset import SegDataset
ds = SegDataset('/home/Final/data/BUSI', 'train')
print(len(ds))  # 应等于 wc -l data/BUSI/id/train.txt → 623
"
```

### Phase 2：评估先行（0.5 天）

| 任务 | 产出 |
|------|------|
| `eval.py` | 加载任意模型 + 在 test 上输出 IoU/F1 |
| 用随机初始化模型跑通 | 确保 pipeline 无误 |

**先能评再能训**，避免训练几小时后才发现指标/数据有 bug。

### Phase 3：训练框架（1–2 天）

| 任务 | 产出 |
|------|------|
| `models/` 注册 5 个模型 | import 原网络 |
| `trainer.py` + `train.py` | 统一训练循环 |
| 修复 CMUNeXt-LLM layer 传参 | 在 wrapper 里 patch，尽量不碰 LLM4Seg 原文件；或最小改动 `CMUNeXt.py` |

**验证：** 在 BUSI 上每个模型跑 2 epoch smoke test。

### Phase 4：批量实验 + 汇总（跑机）

| 任务 | 产出 |
|------|------|
| 批量训练脚本 `scripts/run_all.sh` | 按数据集 × 模型循环 |
| `collect_results.py` | all_results.csv |
| 对比 Table 1 / Table 2 | 写实验报告 |

### Phase 5：清理（可选）

- `EXPERIMENT_PLAN.md` 中过时的 LLM4Seg 数据预处理章节标记为 deprecated
- 旧 `prepare_llm4seg_data.py` 不再需要

---

## 9. 已确认决策（2025-06-08）

| 编号 | 决策 |
|------|------|
| Q1 | **全 256**（与论文一致，横向对比公平；已实现） |
| Q2 | **全部 100 epoch** |
| Q3 | **LLM4Seg albumentations 增强** |
| Q4 | **BUSI + KvasirSEG + tnscui**（不跑 ISIC） |
| Q5 | **LLaMA + DeepSeek 都跑** |
| Q6 | **U_Net-LLM 要做**，Phase 5 最后实现（已预留接口） |
| Q7 | **新建 `experiments/`，不改原目录** |
| Q8 | **每 epoch 评估 val**（选 val IoU 最优 checkpoint） |
| Q9 | **统一 sigmoid > 0.5，去掉 min-max**（已实现） |
| Q10 | **seed = 41** |

**训练超参（全部模型统一，以 LLM4Seg / 论文为准）：**

- img_size=256, batch_size=8, epochs=100, SGD lr=0.01, momentum=0.9, weight_decay=1e-4
- 损失：BCEDiceLoss
- LR 调度：poly decay `lr * (1 - iter/max_iter)^0.9`
- 指标：IoU + F1；选模：val IoU

**数据读取（以 method 为准）：**

- 路径：`data/{DS}/{split}/image|mask/`
- 索引：`data/{DS}/id/{split}.txt`

---

## 9b. 原待确认问题（存档）

### Q1. 输入尺寸是否统一？

| 选项 | 说明 |
|------|------|
| **A. 全部 352** | method 不变；CMUNeXt 改尺寸（与论文原始设置不同，但对比更公平） |
| **B. 全部 256** | 与论文 CMUNeXt 一致；method 三个网络改尺寸 |
| **C. 各模型保持原始** | U_Net 用 352，CMUNeXt 用 256；对比时注明「尺寸不同」 |

### Q2. 训练轮数和选模指标？

| 选项 | 说明 |
|------|------|
| **A. 全部 300 epoch，val IoU 选最优** | 最利于公平对比，但训练时间长 |
| **B. method 100 epoch，CMUNeXt 300 epoch** | 各保持原设定，对比有保留 |
| **C. 全部 100 epoch，val IoU 选最优** | 折中 |

### Q3. 数据增强用哪套？

| 选项 | 说明 |
|------|------|
| **A. 全部用 method 的 torchvision 增强** | 旋转 90° + 水平/垂直翻转 + ImageNet 归一化 |
| **B. 全部用 LLM4Seg 的 albumentations** | RandomRotate90 + Flip + /255 归一化 |
| **C. 各模型保持各自原始增强** | 对比有保留 |

### Q4. 实际跑哪些数据集？

你之前说「不跑 ISIC」，请确认：

- [ ] BUSI
- [ ] KvasirSEG
- [ ] tnscui
- [ ] ISIC2017（是否跑？）
- [ ] ISIC2018（是否跑？）

### Q5. LLM 用哪个？

| 选项 | 说明 |
|------|------|
| **A. 只跑 DeepSeek** | 不需 HF 审批，复现 Table 2 一半 |
| **B. LLaMA + DeepSeek 都跑** | 完整 Table 2 |
| **C. 先 DeepSeek，有时间再补 LLaMA** | 推荐 |

### Q6. 要不要实现 UNet + LLM？

论文 Table 1 有 UNet+LLM > UNet，但源码未提供。

- [ ] **不做**，只比 U_Net baseline vs CMUNeXt-LLM
- [ ] **要做**，需要额外开发（预估 +2–3 天）

### Q7. 改代码的范围？

| 选项 | 说明 |
|------|------|
| **A. 新建 `experiments/`，不动 method/ 和 LLM4Seg/** | 推荐，原代码作 archive |
| **B. 直接改 method/ 和 LLM4Seg/ 原文件** | 改动分散，不好回溯 |

### Q8. 训练时 val 集评估频率？

- [ ] 每 epoch 评估一次（默认）
- [ ] 每 N epoch 评估一次（N = ?）

### Q9. 测试时预测后处理？

method `test_2d_BIN.py` 对每张图做了 **min-max 归一化**再阈值 0.5，LLM4Seg 直接 sigmoid > 0.5。

统一方案建议：**全部直接 sigmoid > 0.5，不做 min-max**（与 LLM4Seg / 论文一致）。是否同意？

### Q10. 随机种子？

- method 默认 200，LLM4Seg 默认 41。统一为哪个？建议 **统一 41** 或 **统一 200**。

---

## 10. 统一后的命令示例（预览）

确认 §9 后，最终日常使用只需这些命令：

```bash
cd /home/Final
conda activate llm4seg

# 训练
python experiments/train.py --model U_Net      --dataset BUSI --gpu 0
python experiments/train.py --model UNetpp     --dataset BUSI --gpu 0
python experiments/train.py --model TransUnet  --dataset BUSI --gpu 0
python experiments/train.py --model CMUNeXt    --dataset BUSI --gpu 0
python experiments/train.py --model CMUNeXt-LLM --dataset BUSI --gpu 0 \
  --llm_mode deepseek --llm_layer 27

# 测试（test 集，输出 IoU + F1）
python experiments/eval.py --model U_Net --dataset BUSI \
  --ckpt results/U_Net_BUSI/best.pth --split test

# 批量 + 汇总
bash experiments/scripts/run_all.sh
python experiments/collect_results.py
# → results/all_results.csv
```

**对比 Table 1：**

```
CMUNeXt-LLM-DeepSeek  >  CMUNeXt  >  U_Net / UNetpp / TransUnet
（在各数据集 test IoU 和 F1 上验证）
```

**对比 Table 2：**

```
CMUNeXt-LLM-LLaMA  vs  CMUNeXt-LLM-DeepSeek
（同数据集、同管线，只换 LLM）
```

---

## 附录：统一前后对比

| 项目 | 统一前 | 统一后 |
|------|--------|--------|
| 数据格式 | 两套 | 一套（method 格式 + id/ txt） |
| 数据预处理 | 需要 prepare_llm4seg_data.py | 不需要 |
| 训练入口 | 6 个不同脚本 | 1 个 `train.py` |
| 测试入口 | 4 个不同脚本 | 1 个 `eval.py` |
| 指标 | Dice / Jaccard / 各种混乱 | **IoU + F1** |
| 结果汇总 | 手动拼 CSV | `collect_results.py` |
| 公平对比 | 不可比 | 可比（除 loss/optimizer 可按模型保留） |

---

**下一步：** 请回复 [§9 需要你确认的问题](#9-需要你确认的问题)（Q1–Q10，直接写选项字母即可）。确认后我开始写 `experiments/` 代码。
