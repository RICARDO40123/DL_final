"""损失函数：统一使用 LLM4Seg 的 BCEDiceLoss。"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        bce = F.binary_cross_entropy_with_logits(input, target)
        smooth = 1e-5
        pred = torch.sigmoid(input)
        num = target.size(0)
        pred = pred.view(num, -1)
        target = target.view(num, -1)
        intersection = pred * target
        dice = (2.0 * intersection.sum(1) + smooth) / (pred.sum(1) + target.sum(1) + smooth)
        dice = 1 - dice.sum() / num
        return 0.5 * bce + dice
