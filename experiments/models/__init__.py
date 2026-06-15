"""模型注册表：薄封装 method/ 与 LLM4Seg/ 原有网络。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method" / "U_Net"))
sys.path.insert(0, str(ROOT / "method" / "UNetpp"))
sys.path.insert(0, str(ROOT / "method" / "TransUnet"))
sys.path.insert(0, str(ROOT / "LLM4Seg"))

from experiments.common.config import TrainConfig

SUPPORTED_MODELS = [
    "U_Net", "UNetpp", "TransUnet",
    "CMUNeXt", "CMUNeXt-LLM",
    "CMUNeXt-LLM-AttnPost", "CMUNeXt-LLM-AttnPre",
    "U_Net-LLM",
]


def build_cmunext_llm(cfg: TrainConfig):
    """构建 CMUNeXt-LLM，用正确 layer 替换默认 llm4seg 模块。"""
    import gc
    import torch
    from experiments.common.llm_weights import patch_llm_loaders
    from network.CMUNeXt import cmunext_llm
    from network.llm4seg import LLM4Seg

    patch_llm_loaders()
    model = cmunext_llm(
        unfreeze=cfg.llm_unfreeze,
        need_init=cfg.llm_need_init,
        mode=cfg.llm_mode,
    )
    del model.llm4seg
    gc.collect()
    torch.cuda.empty_cache()
    model.llm4seg = LLM4Seg(
        unfreeze=cfg.llm_unfreeze,
        need_init=cfg.llm_need_init,
        mode=cfg.llm_mode,
        channel=256,
        layer=cfg.llm_layer,
        h=16, w=16,
    )
    return model


def build_model(cfg: TrainConfig):
    name = cfg.model

    if name == "U_Net":
        from U_Net import U_Net
        return U_Net()

    if name == "UNetpp":
        from UNetpp import NestedUNet
        return NestedUNet(in_channel=3, out_channel=1)

    if name == "TransUnet":
        from TransUnet import TransUnet
        return TransUnet()

    if name == "CMUNeXt":
        from network.CMUNeXt import cmunext
        return cmunext()

    if name == "CMUNeXt-LLM":
        if not cfg.llm_mode:
            raise ValueError("CMUNeXt-LLM requires --llm_mode llama|deepseek")
        return build_cmunext_llm(cfg)

    if name in ("CMUNeXt-LLM-AttnPost", "CMUNeXt-LLM-AttnPre"):
        if not cfg.llm_mode:
            raise ValueError(f"{name} requires --llm_mode llama|deepseek")
        from experiments.models.cmunext_llm_attn import build_cmunext_llm_attn

        attn_position = "post" if name == "CMUNeXt-LLM-AttnPost" else "pre"
        return build_cmunext_llm_attn(cfg, attn_position=attn_position)

    if name == "U_Net-LLM":
        if not cfg.llm_mode:
            raise ValueError("U_Net-LLM requires --llm_mode llama|deepseek")
        from experiments.models.u_net_llm import build_u_net_llm

        return build_u_net_llm(cfg)

    raise ValueError(f"Unknown model: {name}. Supported: {SUPPORTED_MODELS}")
