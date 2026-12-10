"""AIForge U-Net inference reference, extracted from train_aiforge_unet.py.

Usage: python aiforge_unet_inference_reference.py unet_best.pt page.png
Screens for AI-inpainted local edits only. Scores are not calibrated probabilities.
Contains no training loop or augmentation.
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import ResNet34_Weights, resnet34
from torchvision.transforms.functional import to_tensor

ARCH = "resnet34_unet_hp_v1"
CROP, STRIDE, TOP_PIXELS, INFER_BATCH = 512, 384, 200, 16  # replaced by checkpoint values


def conv_block(c_in, c_out):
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


def load_checkpoint(path, device="cpu"):
    """Strict load; also applies the checkpoint's crop, stride and top_pixels."""
    global CROP, STRIDE, TOP_PIXELS
    ck = torch.load(path, map_location="cpu", weights_only=True)
    missing = {"arch", "model", "threshold", "epoch", "val_metrics",
               "crop", "stride", "top_pixels"} - ck.keys()
    if missing or ck["arch"] != ARCH:
        raise ValueError(f"Bad checkpoint: missing={missing}, arch={ck.get('arch')}")
    CROP, STRIDE, TOP_PIXELS = ck["crop"], ck["stride"], ck["top_pixels"]
    model = UNet(pretrained=False)
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


def crop_pad(img: Image.Image, left: int, top: int, fill) -> Image.Image:
    out = Image.new(img.mode, (CROP, CROP), fill)
    out.paste(img.crop((left, top, min(left + CROP, img.width),
                        min(top + CROP, img.height))), (0, 0))
    return out


def starts(length: int) -> list:
    if length <= CROP:
        return [0]
    s = list(range(0, length - CROP + 1, STRIDE))
    if s[-1] != length - CROP:
        s.append(length - CROP)
    return s


@torch.no_grad()
def score_page(model, path, device, amp) -> float:
    img = Image.open(path).convert("RGB")
    boxes = [(x, y) for y in starts(img.height) for x in starts(img.width)]
    best = 0.0
    for i in range(0, len(boxes), INFER_BATCH):
        batch = torch.stack([to_tensor(crop_pad(img, x, y, (255, 255, 255)))
                             for x, y in boxes[i:i + INFER_BATCH]]).to(device)
        with torch.autocast(device_type=device, enabled=amp):
            logits = model(batch)
        probs = torch.sigmoid(logits.float()).flatten(1)
        top = probs.topk(min(TOP_PIXELS, probs.shape[1]), dim=1).values.mean(1)
        best = max(best, float(top.max()))
    return best


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_checkpoint(sys.argv[1], device)
    score = score_page(model, sys.argv[2], device, device == "cuda")
    print(f"epoch={ck['epoch']} score={score:.10f} threshold={ck['threshold']:.10f} "
          f"flagged={score >= ck['threshold']}")
