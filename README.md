# DL_final · LLM4Seg 医学图像分割复现

本项目是深度学习课程期末大作业，复现并扩展 MICCAI 2025 的 LLM4Seg（*Pre-trained LLM is a Semantic-Aware and Generalizable Segmentation Booster*）。项目统一了模型的训练与评估流程，在 BUSI、KvasirSEG 和 TNSCUI 上检验预训练语言模型层对分割的影响，并在 BUSI 上分析失败样本、比较注意力模块的插入位置。

## 方法

医学图像中的低对比度和模糊边界容易造成漏检与误检。LLM4Seg 在 CNN 编码器和解码器之间加入一个冻结的预训练 LLM 层，用自注意力在图像不同位置之间交换信息。

```text
CNN 编码器 → 展平空间维度并投影 → 冻结的 LLM 层
           → 投影回原通道数并恢复特征图 → CNN 解码器 → 分割掩膜
```

输入 LLM 的是图像特征 token，不需要文本提示。默认训练 CNN 和投影适配器，保留 LLM 层的预训练权重。除 CMUNeXt 外，项目也在 U-Net 的瓶颈处接入同一模块。

## 环境与数据

原实验环境为 Linux、Python 3.10、PyTorch 2.5.1（CUDA 12.1）和 RTX 4090。训练与评估入口均要求 CUDA GPU。以下命令在仓库根目录执行，PyTorch 安装命令对应原实验环境。

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

统一入口的 `--dataset` 可选 `BUSI`、`KvasirSEG` 或 `tnscui`，名称区分大小写。使用仓库已有的 `data/`，并保留每个数据集的固定划分和索引文件：

```text
data/<dataset>/
├── train/         # image/ 和 mask/
├── val/           # image/ 和 mask/
├── test/          # image/ 和 mask/
└── id/            # train.txt、val.txt、test.txt
```

| 数据集 | 分割任务 | 训练 | 验证 | 测试 |
| --- | --- | ---: | ---: | ---: |
| BUSI | 乳腺超声病灶 | 624 | 78 | 78 |
| KvasirSEG | 内镜息肉 | 800 | 100 | 100 |
| TNSCUI | 甲状腺超声结节 | 2915 | 364 | 365 |

主实验使用固定的约 8∶1∶1 划分、256×256 输入、SGD（初始学习率 0.01，权重衰减 1e-4）、BCE + Dice 损失和种子 41，训练 100 轮。通常使用 batch size 8，汇报中的 U-Net + LLM 实验因显存限制使用 4。原论文或配套源码采用不同的数据划分、评估集和训练设置，因此下文比较本项目同一测试集内的结果。当前结果对应单次运行。

## 训练与评估

以 BUSI 上的 CMUNeXt 基线为例。训练以验证集 IoU 选择最佳检查点，评估默认使用测试集并输出 IoU 和 F1。

```bash
python experiments/train.py --model CMUNeXt --dataset BUSI --data_root data --results_root runs --epochs 100
python experiments/eval.py --model CMUNeXt --dataset BUSI --data_root data --results_root runs --ckpt runs/CMUNeXt_BUSI/best.pth
```

结果写入 `runs/CMUNeXt_BUSI/`，其中 `best_val_metrics.json` 记录最佳验证结果，`test_metrics.json` 记录测试结果。其他基线可通过 `--model U_Net`、`--model UNetpp` 或 `--model TransUnet` 选择。

LLM 变体包括 `CMUNeXt-LLM`、`U_Net-LLM`、`CMUNeXt-LLM-AttnPre` 和 `CMUNeXt-LLM-AttnPost`。训练和评估时都需指定相同的 `--llm_mode`（`llama` 或 `deepseek`）。加载器从 `/home/Final/weights/` 读取 `Llama-3.2-1B` 或 `DeepSeek-R1-Distill-Qwen-1.5B`，可参考 [权重下载脚本](scripts/download_weights.sh)。脚本同样假设仓库位于 `/home/Final`，使用其他位置时可将脚本与 [权重加载器](experiments/common/llm_weights.py) 的路径一起调整。

```bash
python experiments/train.py --model CMUNeXt-LLM --llm_mode deepseek --dataset BUSI --data_root data --results_root runs --epochs 100
python experiments/eval.py --model CMUNeXt-LLM --llm_mode deepseek --dataset BUSI --data_root data --results_root runs --ckpt runs/CMUNeXt-LLM-Deepseek_BUSI/best.pth
```

层号从 0 开始。汇报中的 DeepSeek 使用第 27 层，Llama-3.2-1B 使用第 14 层。[当前代码](experiments/common/config.py) 的 Llama 默认层号为 15。按汇报设置复现时，在 Llama 的训练和评估命令中均显式传入 `--llm_layer 14`。

## 实验结果

以下是主实验中 CMUNeXt 及其两种 LLM 变体的测试集结果，单元格按 **IoU / F1** 展示。

| 模型 | BUSI | KvasirSEG | TNSCUI |
| --- | ---: | ---: | ---: |
| CMUNeXt | 0.6700 / 0.6379 | 0.8311 / 0.9000 | 0.7643 / 0.8449 |
| CMUNeXt + Llama | 0.6636 / 0.6470 | 0.8065 / 0.8756 | 0.7656 / 0.8476 |
| CMUNeXt + DeepSeek | 0.6889 / 0.6641 | 0.8101 / 0.8835 | 0.7594 / 0.8416 |

DeepSeek 变体在 BUSI 上将 CMUNeXt 的 IoU 从 67.00% 提高到 68.89%。KvasirSEG 上 CMUNeXt 基线的 IoU 更高，TNSCUI 上则由 TransUNet 取得主实验最高 IoU（77.78%）。BUSI 的 300 轮补充实验中，CMUNeXt 和 CMUNeXt + Llama 分别取得 68.93% 和 68.76% IoU。LLM 的收益随数据集和训练设置而变化。参见 [主实验与 U-Net 扩展](results/all_results.csv) 和 [BUSI 300 轮实验](results_300ep/all_results.csv)。

### BUSI 失败分析与注意力消融

CMUNeXt + DeepSeek 在 BUSI 测试集 IoU 最低的 10 个样本中，有 6 个来自正常图像。正常图像在整个测试集里占 14/78，这些样本上的前景预测属于假阳性。项目据此用 EMCAD 的通道注意力（CAB）和空间注意力（SAB）对特征加权，比较在 LLM 层之前（AttnPre）和之后（AttnPost）插入注意力的效果。参见 [失败样本统计](results/CMUNeXt-LLM-Deepseek_BUSI/failure_analysis/failure_analysis.json) 和 [注意力模块实现](experiments/models/cmunext_llm_attn.py)。

| BUSI 模型 | 测试 IoU | 测试 F1 | 相对原 DeepSeek 变体的 IoU |
| --- | ---: | ---: | ---: |
| CMUNeXt + DeepSeek | 0.6889 | 0.6641 | — |
| AttnPre | 0.6958 | 0.6514 | +0.69 个百分点 |
| AttnPost | 0.6841 | 0.6550 | −0.48 个百分点 |

AttnPre 提高了平均 IoU，F1 则有所下降。对照图中，`normal (77)` 的假阳性区域缩小，而 `benign (116)` 的小病灶在两种模型中依然漏检。可对照查看 [原 DeepSeek 变体的失败样本](results/CMUNeXt-LLM-Deepseek_BUSI/failure_analysis/figures)、[AttnPre 的失败样本](results_improvement/CMUNeXt-LLM-AttnPre-Deepseek_BUSI/failure_analysis/figures) 和 [完整消融结果](results_improvement/all_results.csv)。

更多实验细节见 [实验报告](EXPERIMENT_REPORT.md)。

## 代码目录

- [`experiments/`](experiments/)：统一训练、评估、结果汇总及失败样本分析，批量实验脚本位于 [`experiments/scripts/`](experiments/scripts/)。
- [`LLM4Seg/`](LLM4Seg/)：原方法实现及论文引用信息，见 [原项目说明](LLM4Seg/README.md)。
- [`method/`](method/)：U-Net、UNet++ 和 TransUNet 等对照方法。
