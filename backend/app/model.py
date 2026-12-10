"""The U-Net served by this app.

This module is the model code from ``aiforge_unet_inference_reference.py``, which was
extracted from the training script ``train_aiforge_unet.py`` after training. The
architecture, the six-channel input construction, the decoder and the output upsampling
are kept byte-for-byte equivalent so a page score can be reproduced.

Input is RGB float in ``[0, 1]``. The model normalizes RGB itself and adds three high-pass
residual channels, so the backend must never normalize the image again.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

ARCH = "resnet34_unet_hp_v1"


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True))


class UNet(nn.Module):
    def __init__(self, pretrained: bool):
        super().__init__()
        enc = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        old = enc.conv1.weight.detach().clone()
        enc.conv1 = nn.Conv2d(6, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            enc.conv1.weight.copy_(torch.cat([old, old], dim=1) * 0.5)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.layers = nn.ModuleList([enc.layer1, enc.layer2, enc.layer3, enc.layer4])
        self.up3 = conv_block(512 + 256, 256)
        self.up2 = conv_block(256 + 128, 128)
        self.up1 = conv_block(128 + 64, 64)
        self.up0 = conv_block(64 + 64, 32)
        self.head = nn.Conv2d(32, 1, 1)
        nn.init.constant_(self.head.bias, -4.0)  # edits cover few pixels
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encoder_parameters(self):
        return list(self.stem.parameters()) + list(self.layers.parameters())

    def forward(self, x):  # x: RGB in [0, 1]
        residual = (x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)) * 10.0
        h = self.stem(torch.cat([(x - self.mean) / self.std, residual], dim=1))
        skips = [h]
        h = self.pool(h)
        for layer in self.layers:
            h = layer(h)
            skips.append(h)
        h = skips.pop()
        for block in (self.up3, self.up2, self.up1, self.up0):
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(torch.cat([h, skip], dim=1))
        return F.interpolate(self.head(h), size=x.shape[-2:], mode="bilinear", align_corners=False)


def build_unet() -> UNet:
    """Instantiate the architecture with no trained weights, ready for a strict load."""
    return UNet(pretrained=False)
