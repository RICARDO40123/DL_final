"""U_Net-LLM: U-Net bottleneck + LLM4Seg. Does not modify method/U_Net source."""

from __future__ import annotations

import gc

import torch
import torch.nn as nn

from experiments.common.config import TrainConfig

BOTTLENECK_CHANNELS = 1024
BOTTLENECK_SIZE = 16


class U_Net_LLM(nn.Module):
    """U-Net with LLM4Seg at encoder bottleneck (1024 x 16 x 16)."""

    def __init__(
        self,
        unfreeze: bool = False,
        need_init: bool = False,
        mode: str = "llama",
        llm_layer: int = 15,
        input_channel: int = 3,
        num_classes: int = 1,
    ):
        super().__init__()
        from U_Net import conv_block, up_conv
        from network.llm4seg import LLM4Seg

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Conv1 = conv_block(ch_in=input_channel, ch_out=64)
        self.Conv2 = conv_block(ch_in=64, ch_out=128)
        self.Conv3 = conv_block(ch_in=128, ch_out=256)
        self.Conv4 = conv_block(ch_in=256, ch_out=512)
        self.Conv5 = conv_block(ch_in=512, ch_out=BOTTLENECK_CHANNELS)

        self.llm4seg = LLM4Seg(
            unfreeze=unfreeze,
            need_init=need_init,
            mode=mode,
            channel=BOTTLENECK_CHANNELS,
            layer=llm_layer,
            h=BOTTLENECK_SIZE,
            w=BOTTLENECK_SIZE,
        )

        self.Up5 = up_conv(ch_in=BOTTLENECK_CHANNELS, ch_out=512)
        self.Up_conv5 = conv_block(ch_in=1024, ch_out=512)
        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Up_conv4 = conv_block(ch_in=512, ch_out=256)
        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Up_conv3 = conv_block(ch_in=256, ch_out=128)
        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Up_conv2 = conv_block(ch_in=128, ch_out=64)
        self.Conv_1x1 = nn.Conv2d(64, num_classes, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x1 = self.Conv1(x)
        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)
        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)
        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)
        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)

        x5 = self.llm4seg(x5)

        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        return self.Conv_1x1(d2)


def build_u_net_llm(cfg: TrainConfig) -> U_Net_LLM:
    """Build U_Net-LLM with patched local LLM weights and correct layer index."""
    from experiments.common.llm_weights import patch_llm_loaders
    from network.llm4seg import LLM4Seg

    patch_llm_loaders()
    model = U_Net_LLM(
        unfreeze=cfg.llm_unfreeze,
        need_init=cfg.llm_need_init,
        mode=cfg.llm_mode,
        llm_layer=cfg.llm_layer,
    )
    del model.llm4seg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.llm4seg = LLM4Seg(
        unfreeze=cfg.llm_unfreeze,
        need_init=cfg.llm_need_init,
        mode=cfg.llm_mode,
        channel=BOTTLENECK_CHANNELS,
        layer=cfg.llm_layer,
        h=BOTTLENECK_SIZE,
        w=BOTTLENECK_SIZE,
    )
    return model
