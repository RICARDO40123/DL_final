from vit_seg_modeling import VisionTransformer as ViT_seg
from vit_seg_modeling import CONFIGS as CONFIGS_ViT_seg
from torch import nn


class TransUnet(nn.Module):
    def __init__(self, img_size=352, input_channel=3, num_classes=1):
        super(TransUnet, self).__init__()
        config_vit = CONFIGS_ViT_seg["R50-ViT-B_16"]
        config_vit.n_classes = num_classes
        config_vit.n_skip = 3

        # 使用传入的 img_size 计算 grid，而不是写死 256
        if img_size % 16 != 0:
            print('Warning: img_size should be divisible by 16')

        config_vit.patches.grid = (int(img_size / 16), int(img_size / 16))

        # 3. 将 img_size 传递给 ViT_seg
        self.net = ViT_seg(config_vit, img_size=img_size, num_classes=num_classes).cuda()

    def forward(self, x):
        return self.net(x)


def transunet(input_channel=3, num_classes=1):
    return TransUnet(input_channel=input_channel, num_classes=num_classes)