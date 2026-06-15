"""CMUNeXt-LLM + EMCAD attention (Post-LLM / Pre-LLM). Does not modify LLM4Seg source."""

from __future__ import annotations

import gc

import torch
import torch.nn as nn

from experiments.common.config import TrainConfig


def _init_conv(module, scheme="normal"):
    if isinstance(module, nn.Conv2d):
        if scheme == "normal":
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        else:
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


class CAB(nn.Module):
    """Channel attention block."""

    def __init__(self, in_channels, out_channels=None, ratio=16, activation="relu"):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        if self.in_channels < ratio:
            ratio = self.in_channels
        reduced = self.in_channels // ratio

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.activation = nn.ReLU(inplace=True)
        self.fc1 = nn.Conv2d(self.in_channels, reduced, 1, bias=False)
        self.fc2 = nn.Conv2d(reduced, self.out_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.apply(lambda m: _init_conv(m, "normal"))

    def forward(self, x):
        avg_out = self.fc2(self.activation(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.activation(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SAB(nn.Module):
    """Spatial attention block."""

    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7, 11), "kernel must be 3 or 7 or 11"
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.apply(lambda m: _init_conv(m, "normal"))

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(out))


class EMCADAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cab = CAB(in_channels=channels)
        self.sab = SAB()

    def forward(self, x):
        return x * self.cab(x) * self.sab(x)


class CMUNeXt_LLM_Attn(nn.Module):
    """
    CMUNeXt-LLM with EMCAD at bottleneck.
    attn_position: "post" (LLM -> EMCAD) or "pre" (EMCAD -> LLM)
    """

    def __init__(
        self,
        unfreeze=False,
        need_init=False,
        mode="deepseek",
        attn_position="post",
        input_channel=3,
        num_classes=1,
        dims=None,
        depths=None,
        kernels=None,
        llm_layer=27,
    ):
        super().__init__()
        if attn_position not in ("post", "pre"):
            raise ValueError(f"attn_position must be 'post' or 'pre', got {attn_position!r}")

        dims = dims or [16, 32, 128, 160, 256]
        depths = depths or [1, 1, 1, 3, 1]
        kernels = kernels or [3, 3, 7, 7, 7]

        self.attn_position = attn_position
        self._build_backbone(
            unfreeze, need_init, mode, input_channel, num_classes, dims, depths, kernels, llm_layer
        )
        self.emcad_attn = EMCADAttention(channels=dims[4])

    def _build_backbone(
        self, unfreeze, need_init, mode, input_channel, num_classes, dims, depths, kernels, llm_layer
    ):
        from network.CMUNeXt import CMUNeXtBlock, conv_block, fusion_conv, up_conv
        from network.llm4seg import LLM4Seg

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stem = conv_block(ch_in=input_channel, ch_out=dims[0])
        self.encoder1 = CMUNeXtBlock(ch_in=dims[0], ch_out=dims[0], depth=depths[0], k=kernels[0])
        self.encoder2 = CMUNeXtBlock(ch_in=dims[0], ch_out=dims[1], depth=depths[1], k=kernels[1])
        self.encoder3 = CMUNeXtBlock(ch_in=dims[1], ch_out=dims[2], depth=depths[2], k=kernels[2])
        self.encoder4 = CMUNeXtBlock(ch_in=dims[2], ch_out=dims[3], depth=depths[3], k=kernels[3])
        self.encoder5 = CMUNeXtBlock(ch_in=dims[3], ch_out=dims[4], depth=depths[4], k=kernels[4])

        self.llm4seg = LLM4Seg(
            unfreeze=unfreeze,
            need_init=need_init,
            mode=mode,
            channel=dims[4],
            layer=llm_layer,
            h=16,
            w=16,
        )

        self.Up5 = up_conv(ch_in=dims[4], ch_out=dims[3])
        self.Up_conv5 = fusion_conv(ch_in=dims[3] * 2, ch_out=dims[3])
        self.Up4 = up_conv(ch_in=dims[3], ch_out=dims[2])
        self.Up_conv4 = fusion_conv(ch_in=dims[2] * 2, ch_out=dims[2])
        self.Up3 = up_conv(ch_in=dims[2], ch_out=dims[1])
        self.Up_conv3 = fusion_conv(ch_in=dims[1] * 2, ch_out=dims[1])
        self.Up2 = up_conv(ch_in=dims[1], ch_out=dims[0])
        self.Up_conv2 = fusion_conv(ch_in=dims[0] * 2, ch_out=dims[0])
        self.Conv_1x1 = nn.Conv2d(dims[0], num_classes, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x1 = self.stem(x)
        x1 = self.encoder1(x1)
        x2 = self.Maxpool(x1)
        x2 = self.encoder2(x2)
        x3 = self.Maxpool(x2)
        x3 = self.encoder3(x3)
        x4 = self.Maxpool(x3)
        x4 = self.encoder4(x4)
        x5 = self.Maxpool(x4)
        x5 = self.encoder5(x5)

        if self.attn_position == "pre":
            x5 = self.emcad_attn(x5)
        x5 = self.llm4seg(x5)
        if self.attn_position == "post":
            x5 = self.emcad_attn(x5)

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


def build_cmunext_llm_attn(cfg: TrainConfig, attn_position: str) -> CMUNeXt_LLM_Attn:
    """Build AttnPost or AttnPre variant with patched LLM layer index."""
    import torch
    from experiments.common.llm_weights import patch_llm_loaders
    from network.llm4seg import LLM4Seg

    patch_llm_loaders()
    model = CMUNeXt_LLM_Attn(
        unfreeze=cfg.llm_unfreeze,
        need_init=cfg.llm_need_init,
        mode=cfg.llm_mode,
        attn_position=attn_position,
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
        channel=256,
        layer=cfg.llm_layer,
        h=16,
        w=16,
    )
    return model
