#!/usr/bin/env python3
"""The density network: predict where objects are, cheaply, as density+scale grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import _bootstrap as B

B.require("torch", "pip install torch")

import timm
import torchvision
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

__all__ = [
    "DensitySpec", "build_target", "build_model", "count_gflops",
    "predict_density_map", "integrate_tiles",
]


# Target construction
@dataclass
class DensitySpec:
    """Everything that fixes the shape of the learning problem."""

    input_size: int = 512       # network input edge (square)
    stride: int = 16            # input_size / stride = output grid edge
    sigma_cells: float = 1.0    # Gaussian splat width, in grid cells
    scale_norm: float = 64.0    # object px divided by this before regression

    @property
    def grid(self) -> int:
        return self.input_size // self.stride


def _gaussian_splat(grid: int, xs: np.ndarray, ys: np.ndarray,
                    weights: np.ndarray, sigma: float) -> np.ndarray:
    """Splat points onto a (grid, grid) map, preserving total weight."""
    out = np.zeros((grid, grid), dtype=np.float32)
    if len(xs) == 0:
        return out

    if sigma <= 0:                       # degenerate case: plain histogram
        gx = np.clip(xs.astype(int), 0, grid - 1)
        gy = np.clip(ys.astype(int), 0, grid - 1)
        np.add.at(out, (gy, gx), weights)
        return out

    rad = max(1, int(np.ceil(3 * sigma)))
    ax = np.arange(-rad, rad + 1)
    for x, y, w in zip(xs, ys, weights):
        ix, iy = int(np.floor(x)), int(np.floor(y))
        gx = np.exp(-((ax + ix - x + 0.5) ** 2) / (2 * sigma ** 2))
        gy = np.exp(-((ax + iy - y + 0.5) ** 2) / (2 * sigma ** 2))
        patch = np.outer(gy, gx)
        s = patch.sum()
        if s <= 0:
            continue
        patch *= w / s

        y0, y1 = iy - rad, iy + rad + 1
        x0, x1 = ix - rad, ix + rad + 1
        cy0, cx0 = max(0, y0), max(0, x0)
        cy1, cx1 = min(grid, y1), min(grid, x1)
        if cy0 >= cy1 or cx0 >= cx1:
            continue
        out[cy0:cy1, cx0:cx1] += patch[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]

    # Mass lost off the edges is restored, so sum == object count.
    total = out.sum()
    want = float(weights.sum())
    if total > 1e-9 and want > 0:
        out *= want / total
    return out


def build_target(boxes: np.ndarray, width: int, height: int,
                 spec: DensitySpec) -> tuple[np.ndarray, np.ndarray]:
    """Ground-truth (density, scale) grids from absolute xyxy boxes."""
    g = spec.grid
    if len(boxes) == 0:
        return np.zeros((g, g), np.float32), np.zeros((g, g), np.float32)

    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    size = np.sqrt(np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
                   * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))

    # image px -> grid coords (the same squash the image undergoes)
    gx = cx / max(1, width) * g
    gy = cy / max(1, height) * g

    ones = np.ones(len(boxes), dtype=np.float64)
    density = _gaussian_splat(g, gx, gy, ones, spec.sigma_cells)
    # Scale is intensive: size-weighted mass / plain mass = local weighted mean.
    num = _gaussian_splat(g, gx, gy, size, spec.sigma_cells)
    den = _gaussian_splat(g, gx, gy, ones, spec.sigma_cells)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(den > 1e-6, num / np.maximum(den, 1e-9), 0.0)
    return density.astype(np.float32), (scale / spec.scale_norm).astype(np.float32)


# Models
def _cbr(cin: int, cout: int, stride: int = 1, k: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class TinyDensityNet(nn.Module):
    """Purpose-built density CNN. Stride 16, two output channels."""

    def __init__(self, width: int = 16, out_channels: int = 2):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            _cbr(3, w, stride=2),          # /2
            _cbr(w, w * 2, stride=2),      # /4
            _cbr(w * 2, w * 4, stride=2),  # /8
            _cbr(w * 4, w * 4, stride=2),  # /16
        )
        self.neck = nn.Sequential(
            _cbr(w * 4, w * 4),
            _cbr(w * 4, w * 4),
        )
        self.head = nn.Conv2d(w * 4, out_channels, 1)

    def forward(self, x):
        return self.head(self.neck(self.stem(x)))


class ResNet18Density(nn.Module):
    """ImageNet ResNet-18 truncated at stride 16, plus a small head."""

    def __init__(self, out_channels: int = 2, pretrained: bool = True):
        super().__init__()
        B.require("torchvision", "pip install torchvision")

        w = "DEFAULT" if pretrained else None
        m = torchvision.models.resnet18(weights=w)
        # conv1..layer3 -> stride 16
        self.backbone = nn.Sequential(
            m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3)
        self.head = nn.Sequential(_cbr(256, 128, k=3), nn.Conv2d(128, out_channels, 1))

    def forward(self, x):
        return self.head(self.backbone(x))


class ViTTinyDensity(nn.Module):
    """ImageNet ViT-Tiny/16 -> stride 16 token grid, plus a linear head."""

    def __init__(self, out_channels: int = 2, pretrained: bool = True,
                 input_size: int = 512):
        super().__init__()
        B.require("timm", "pip install timm")

        self.vit = timm.create_model(
            "vit_tiny_patch16_224", pretrained=pretrained,
            img_size=input_size, num_classes=0, global_pool="")
        dim = self.vit.embed_dim
        self.head = nn.Conv2d(dim, out_channels, 1)
        self.n_prefix = getattr(self.vit, "num_prefix_tokens", 1)

    def forward(self, x):
        t = self.vit.forward_features(x)           # (B, N(+prefix), D)
        t = t[:, self.n_prefix:, :]
        b, n, d = t.shape
        g = int(round(n ** 0.5))
        t = t.transpose(1, 2).reshape(b, d, g, g)
        return self.head(t)


class _TVBackboneDensity(nn.Module):
    """Shared plumbing for torchvision backbones truncated at stride 16.

    Output is interpolated to exactly (spec.grid, spec.grid): torchvision
    ceil-modes can be off by one cell (SqueezeNet at 512 gives 31, not 32).
    """

    def __init__(self, out_channels: int, head_ch: int, input_size: int = 512,
                 grid: int = 32):
        super().__init__()
        self.head = nn.Conv2d(head_ch, out_channels, 1)
        self.grid = grid if input_size == 512 else input_size // 16

    def forward(self, x):
        y = self.head(self.backbone(x))
        if y.shape[-1] != self.grid:
            y = F.interpolate(y, size=(self.grid, self.grid),
                              mode="bilinear", align_corners=False)
        return y


class EffNetB0Density(_TVBackboneDensity):
    """EfficientNet-B0 truncated at stride 16 (features[:7], 192 ch)."""

    def __init__(self, out_channels: int = 2, pretrained: bool = True,
                 input_size: int = 512):
        super().__init__(out_channels, head_ch=192, input_size=input_size)
        B.require("torchvision", "pip install torchvision")
        w = "DEFAULT" if pretrained else None
        m = torchvision.models.efficientnet_b0(weights=w)
        self.backbone = m.features[:7]         # stop at stride 16 (192 ch)


class MBv3SmallDensity(_TVBackboneDensity):
    """MobileNetV3-Small truncated at stride 16 (features[:9], 48 ch)."""

    def __init__(self, out_channels: int = 2, pretrained: bool = True,
                 input_size: int = 512):
        super().__init__(out_channels, head_ch=48, input_size=input_size)
        B.require("torchvision", "pip install torchvision")
        w = "DEFAULT" if pretrained else None
        m = torchvision.models.mobilenet_v3_small(weights=w)
        self.backbone = m.features[:9]


class ShuffleNetDensity(_TVBackboneDensity):
    """ShuffleNetV2-x0.5 truncated after stage3: stride 16, 96 ch."""

    def __init__(self, out_channels: int = 2, pretrained: bool = True,
                 input_size: int = 512):
        super().__init__(out_channels, head_ch=96, input_size=input_size)
        B.require("torchvision", "pip install torchvision")
        w = "DEFAULT" if pretrained else None
        m = torchvision.models.shufflenet_v2_x0_5(weights=w)
        self.backbone = nn.Sequential(m.conv1, m.maxpool, m.stage2, m.stage3)


class SqueezeNetDensity(_TVBackboneDensity):
    """SqueezeNet 1.1: runs at stride 16 throughout, ends in a 512-ch map."""

    def __init__(self, out_channels: int = 2, pretrained: bool = True,
                 input_size: int = 512):
        super().__init__(out_channels, head_ch=512, input_size=input_size)
        B.require("torchvision", "pip install torchvision")
        w = "DEFAULT" if pretrained else None
        m = torchvision.models.squeezenet1_1(weights=w)
        self.backbone = m.features


def build_model(arch: str, spec: DensitySpec, objective: str = "density",
                pretrained: bool = True) -> nn.Module:
    """Build the model; objective='binary' predicts occupancy only."""
    out_ch = 1 if objective == "binary" else 2
    if arch == "tiny":
        return TinyDensityNet(out_channels=out_ch)
    if arch == "tiny_wide":
        return TinyDensityNet(width=32, out_channels=out_ch)
    if arch == "resnet18":
        return ResNet18Density(out_channels=out_ch, pretrained=pretrained)
    if arch == "vit_tiny":
        return ViTTinyDensity(out_channels=out_ch, pretrained=pretrained,
                              input_size=spec.input_size)
    if arch == "effnet_b0":
        return EffNetB0Density(out_channels=out_ch, pretrained=pretrained,
                               input_size=spec.input_size)
    if arch == "mbv3_small":
        return MBv3SmallDensity(out_channels=out_ch, pretrained=pretrained,
                                input_size=spec.input_size)
    if arch == "shufflenet":
        return ShuffleNetDensity(out_channels=out_ch, pretrained=pretrained,
                                input_size=spec.input_size)
    if arch == "squeezenet":
        return SqueezeNetDensity(out_channels=out_ch, pretrained=pretrained,
                                 input_size=spec.input_size)
    raise SystemExit(f"unknown arch: {arch}")


# Cost
@torch.no_grad()
def count_gflops(model: nn.Module, input_size: int) -> tuple[float, float]:
    """(GFLOPs, million params) for one forward pass at ``input_size``.

    MACs counted as 2 FLOPs; ViT attention matmuls are not counted, so a
    ViT's reported cost here is a floor.
    """
    flops = [0]
    hooks = []

    def conv_hook(m, inp, out):
        flops[0] += 2 * m.in_channels * m.out_channels // m.groups \
            * m.kernel_size[0] * m.kernel_size[1] * out.shape[-1] * out.shape[-2]

    def lin_hook(m, inp, out):
        flops[0] += 2 * m.in_features * m.out_features * int(np.prod(out.shape[:-1]))

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))

    was_training = model.training
    model.eval()
    model(torch.zeros(1, 3, input_size, input_size))
    model.train(was_training)
    for h in hooks:
        h.remove()

    params = sum(p.numel() for p in model.parameters()) / 1e6
    return flops[0] / 1e9, params


# Inference -> uavdet DensityMap
def _resample_sum_preserving(m: np.ndarray, gh: int, gw: int) -> np.ndarray:
    t = torch.from_numpy(m)[None, None].float()
    out = F.interpolate(t, size=(gh, gw), mode="bilinear",
                        align_corners=False)[0, 0].numpy()
    s_in, s_out = float(m.sum()), float(out.sum())
    if s_out > 1e-9 and s_in > 0:
        out *= s_in / s_out          # bilinear does not conserve mass
    return out


@torch.no_grad()
def predict_density_map(model: nn.Module, image: np.ndarray, spec: DensitySpec,
                        device: str = "cpu", cell_px: int = 32,
                        objective: str = "density"):
    """HWC uint8 image -> a ``uavdet.tiling.density.DensityMap``."""
    from uavdet.tiling.density import DensityMap

    h, w = image.shape[:2]
    # .copy(): PIL-backed arrays are read-only and torch refuses to share
    # memory with one without warning.
    t = torch.from_numpy(np.ascontiguousarray(image).copy()).permute(2, 0, 1)[None]
    t = t.float().div_(255.0)
    t = F.interpolate(t, size=(spec.input_size, spec.input_size),
                      mode="bilinear", align_corners=False).to(device)

    out = model(t)[0].float().cpu().numpy()
    dens = np.clip(out[0], 0.0, None)
    scale = (np.clip(out[1], 0.0, None) * spec.scale_norm
             if objective != "binary" else np.zeros_like(dens))

    gw = max(1, int(np.ceil(w / cell_px)))
    gh = max(1, int(np.ceil(h / cell_px)))
    dens = _resample_sum_preserving(dens, gh, gw)
    scale = np.asarray(torch.nn.functional.interpolate(
        torch.from_numpy(scale)[None, None].float(), size=(gh, gw),
        mode="bilinear", align_corners=False)[0, 0])

    return DensityMap(density=dens.astype(np.float64),
                      scale=scale.astype(np.float64),
                      cell_px=cell_px, width=w, height=h)


def integrate_tiles(density: np.ndarray, width: int, height: int,
                    tiles: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Predicted object count inside each xyxy tile, from a grid-space map."""
    g_h, g_w = density.shape
    out = np.zeros(len(tiles), dtype=np.float64)
    for i, (x1, y1, x2, y2) in enumerate(tiles):
        cx1 = int(np.floor(x1 / width * g_w))
        cx2 = int(np.ceil(x2 / width * g_w))
        cy1 = int(np.floor(y1 / height * g_h))
        cy2 = int(np.ceil(y2 / height * g_h))
        cx1, cy1 = max(0, cx1), max(0, cy1)
        cx2, cy2 = min(g_w, max(cx1 + 1, cx2)), min(g_h, max(cy1 + 1, cy2))
        out[i] = density[cy1:cy2, cx1:cx2].sum()
    return out
