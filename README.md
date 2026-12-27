# DL_final · LLM4Seg 医学图像分割复现

本项目复现 LLM4Seg，将预训练语言模型层嵌入图像分割网络，并在统一的训练与评估流程下比较有无 LLM 的效果。主实验覆盖 BUSI、KvasirSEG 和 TNSCUI，另在 BUSI 上考察 U-Net 加入 LLM、注意力模块的放置位置，以及训练轮数的影响。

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

## 实验结果

以下是主实验中 CMUNeXt 及其两种 LLM 变体的测试集结果。每一列按 **IoU / F1** 展示。DeepSeek 变体在 BUSI 上的两项指标均高于 CMUNeXt 基线，而在 KvasirSEG 上，基线的两项指标更高。

| 模型 | BUSI | KvasirSEG | TNSCUI |
| --- | ---: | ---: | ---: |
| CMUNeXt | 0.6700 / 0.6379 | 0.8311 / 0.9000 | 0.7643 / 0.8449 |
| CMUNeXt + Llama | 0.6636 / 0.6470 | 0.8065 / 0.8756 | 0.7656 / 0.8476 |
| CMUNeXt + DeepSeek | 0.6889 / 0.6641 | 0.8101 / 0.8835 | 0.7594 / 0.8416 |

完整数据见 [主实验与 U-Net 扩展](results/all_results.csv)、[BUSI 300 轮实验](results_300ep/all_results.csv) 和 [注意力位置对比](results_improvement/all_results.csv)。实验设置、失败样本分析和讨论见 [实验报告](EXPERIMENT_REPORT.md)。

## 代码目录

- [`experiments/`](experiments/)：统一训练、评估、结果汇总及失败样本分析，批量实验脚本位于 [`experiments/scripts/`](experiments/scripts/)。
- [`LLM4Seg/`](LLM4Seg/)：原方法实现及论文引用信息，见 [原项目说明](LLM4Seg/README.md)。
- [`method/`](method/)：U-Net、UNet++ 和 TransUNet 等对照方法。
