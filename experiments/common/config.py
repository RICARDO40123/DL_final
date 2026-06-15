"""统一实验配置。训练超参以 LLM4Seg / 论文为准。"""

from dataclasses import dataclass, field
from typing import Optional

DATA_ROOT = "/home/Final/data"
RESULTS_ROOT = "/home/Final/results"

DATASETS = ["BUSI", "KvasirSEG", "tnscui"]

# LLM 层数（0-indexed）
# Llama-3.2-1B 仅 16 层 (0~15)，论文 README 写 layer=17 针对更大模型，1B 用最后一层
# DeepSeek-R1-Distill-Qwen-1.5B 共 28 层，layer=27 与论文一致
LLM_LAYERS = {
    "llama": 15,      # Llama-3.2-1B 第 16 层（最后一层）
    "deepseek": 27,   # 第 28 层
}


@dataclass
class TrainConfig:
    model: str
    dataset: str
    data_root: str = DATA_ROOT
    results_root: str = RESULTS_ROOT

    # 论文 / LLM4Seg 默认
    img_size: int = 256
    batch_size: int = 8
    epochs: int = 100
    base_lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0001
    seed: int = 41
    num_workers: int = 4

    # LLM4Seg-LLM 专用
    llm_mode: Optional[str] = None       # llama | deepseek
    llm_layer: Optional[int] = None
    llm_unfreeze: bool = False
    llm_need_init: bool = False

    gpu: int = 0

    def result_dir(self) -> str:
        name = self.model
        if self.model == "CMUNeXt-LLM" and self.llm_mode:
            name = f"CMUNeXt-LLM-{self.llm_mode.capitalize()}"
        elif self.model == "CMUNeXt-LLM-AttnPost" and self.llm_mode:
            name = f"CMUNeXt-LLM-AttnPost-{self.llm_mode.capitalize()}"
        elif self.model == "CMUNeXt-LLM-AttnPre" and self.llm_mode:
            name = f"CMUNeXt-LLM-AttnPre-{self.llm_mode.capitalize()}"
        elif self.model == "U_Net-LLM" and self.llm_mode:
            name = f"U_Net-LLM-{self.llm_mode.capitalize()}"
        import os
        return os.path.join(self.results_root, f"{name}_{self.dataset}")

    def apply_model_defaults(self):
        """CMUNeXt-LLM / Attn 变体自动填充 layer。"""
        llm_models = (
            "CMUNeXt-LLM",
            "CMUNeXt-LLM-AttnPost",
            "CMUNeXt-LLM-AttnPre",
            "U_Net-LLM",
        )
        if self.model in llm_models and self.llm_mode and self.llm_layer is None:
            self.llm_layer = LLM_LAYERS[self.llm_mode]
