"""LLM 本地权重路径与加载补丁（支持 ModelScope / HuggingFace 下载到本地）。"""

import os
from pathlib import Path

from transformers import AutoModelForCausalLM

WEIGHTS_ROOT = Path("/home/Final/weights")

LLAMA_PATH = WEIGHTS_ROOT / "Llama-3.2-1B"
DEEPSEEK_PATH = WEIGHTS_ROOT / "DeepSeek-R1-Distill-Qwen-1.5B"


def _check_path(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(
            f"{name} 权重未找到: {path}\n"
            f"请先运行: bash /home/Final/scripts/download_weights.sh"
        )
    safetensors = path / "model.safetensors"
    bin_file = path / "pytorch_model.bin"
    if not safetensors.exists() and not bin_file.exists():
        raise FileNotFoundError(
            f"{name} 目录存在但缺少 model.safetensors: {path}"
        )


def _load_causal_lm(path: Path, label: str, layer: int):
    _check_path(path, label)
    import network.llm4seg as llm_mod
    sin, cos = llm_mod.generate_2d_sin_cos_positional_encoding(16, 16)
    model = AutoModelForCausalLM.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=True
    )
    n_layers = len(model.model.layers)
    if layer >= n_layers:
        print(f"警告: {label} 请求 layer={layer}，但模型只有 {n_layers} 层，改用 layer={n_layers - 1}")
        layer = n_layers - 1
    print(f"{label} (local: {path}) Layer: {layer} / {n_layers - 1}")
    return sin, cos, model.model.layers[layer]


def patch_llm_loaders():
    """在构建 CMUNeXt-LLM 前调用，使 LLM4Seg 从本地目录加载。"""
    import network.llm4seg as llm_mod

    def get_llama(h=16, w=16, layer=14):
        return _load_causal_lm(LLAMA_PATH, "Llama-3.2-1B", layer)

    def get_deepseek(h=16, w=16, layer=27):
        return _load_causal_lm(DEEPSEEK_PATH, "DeepSeek-R1-Distill-Qwen-1.5B", layer)

    llm_mod.get_llama = get_llama
    llm_mod.get_deepseek = get_deepseek
