"""A learned second opinion: a small segmentation network that marks each pixel of a plan as background, room,
wall, door or window. Trained on CubiCasa5K (tools/ml/train_seg.py), so it inherits that dataset's license:
CC BY-NC-SA 4.0, non-commercial use only.

The network sees every plan at one size: scaled so its walls are WALL_PX thick. The caller passes the wall
thickness it measured (image.wall_mask's t), and gets the classes back at the image's own size.

PyTorch is needed only here, and only when a model is used: `uv pip install torch torchvision
--index-url https://download.pytorch.org/whl/cpu`.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

BACKGROUND, ROOM, WALL, DOOR, WINDOW = range(5)
CLASSES = ["background", "room", "wall", "door", "window"]
WALL_PX = 8.0
TILE = 512  # inference tile size (multiple of 32)
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "seg.pt"


def build_model(pretrained: bool = False):
    """U-Net on a ResNet-18 encoder, with a full-resolution branch so 8 px walls keep their edges."""
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    def block(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                             nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)          # /2, 64
            self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
            self.full = block(1, 16)                                    # /1, 16
            self.d4 = block(512 + 256, 256)
            self.d3 = block(256 + 128, 128)
            self.d2 = block(128 + 64, 64)
            self.d1 = block(64 + 64, 64)
            self.d0 = block(64 + 16, 32)
            self.head = nn.Conv2d(32, len(CLASSES), 1)

        def forward(self, x):  # x: (n, 1, h, w) in 0..1, h and w multiples of 32
            up = lambda a, b: torch.cat([nn.functional.interpolate(a, size=b.shape[-2:], mode="bilinear",  # noqa: E731
                                                                   align_corners=False), b], 1)
            f0 = self.full(x)
            s = self.stem((x.repeat(1, 3, 1, 1) - 0.45) / 0.25)  # grey to the encoder's 3 channels
            e1 = self.l1(self.pool(s))
            e2 = self.l2(e1)
            e3 = self.l3(e2)
            e4 = self.l4(e3)
            y = self.d4(up(e4, e3))
            y = self.d3(up(y, e2))
            y = self.d2(up(y, e1))
            y = self.d1(up(y, s))
            y = self.d0(up(y, f0))
            return self.head(y)

    return UNet()


_cache: dict = {}


def load(path: Path | str = DEFAULT_MODEL):
    import torch
    key = str(path)
    if key not in _cache:
        m = build_model()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        m.eval()
        _cache[key] = m
    return _cache[key]


def predict(model, img: np.ndarray) -> np.ndarray:
    """Class probabilities (5, h, w) for a grey image already at WALL_PX scale, in overlapping tiles."""
    import torch
    h, w = img.shape
    ph, pw = max(TILE, -(-h // 32) * 32), max(TILE, -(-w // 32) * 32)
    x = np.full((ph, pw), 255, np.uint8)
    x[:h, :w] = img
    x = torch.from_numpy(x).float().div(255)[None, None]
    out = torch.zeros(len(CLASSES), ph, pw)
    weight = torch.zeros(1, ph, pw)
    step = TILE * 3 // 4
    ys = sorted({*range(0, ph - TILE + 1, step), ph - TILE})
    xs = sorted({*range(0, pw - TILE + 1, step), pw - TILE})
    with torch.no_grad():
        for y in ys:
            for x0 in xs:
                p = model(x[..., y:y + TILE, x0:x0 + TILE]).softmax(1)[0]
                out[:, y:y + TILE, x0:x0 + TILE] += p
                weight[:, y:y + TILE, x0:x0 + TILE] += 1
    return (out / weight)[:, :h, :w].numpy()


def segment(gray: np.ndarray, thickness: float, model_path: Path | str = DEFAULT_MODEL) -> np.ndarray:
    """Class per pixel (uint8, CLASSES), at gray's own size. thickness: the plan's wall thickness in pixels."""
    f = WALL_PX / max(thickness, 1.0)
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    prob = predict(load(model_path), small)
    big = np.stack([cv2.resize(p, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR) for p in prob])
    return big.argmax(0).astype(np.uint8)
