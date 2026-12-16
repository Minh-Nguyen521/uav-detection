from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Sample

__all__ = ["SynthConfig", "SyntheticAerialDataset", "generate_sample"]


@dataclass
class SynthConfig:
    width: int = 1920
    height: int = 1080
    n_images: int = 24

    # --- object population ---
    n_clusters: tuple[int, int] = (2, 6)       # inclusive range
    objects_per_cluster: tuple[int, int] = (15, 70)
    cluster_sigma_frac: tuple[float, float] = (0.015, 0.06)  # of image diagonal
    # Fraction of objects placed uniformly at random (1.0 = fully uniform).
    clustering: float = 0.88
    size_px: tuple[float, float] = (5.0, 25.0)
    aspect_ratio: tuple[float, float] = (0.6, 1.7)
    n_classes: int = 3

    # --- appearance ---
    bg_scales: tuple[int, ...] = (4, 16, 64)   # multi-octave background noise
    contrast: tuple[float, float] = (0.18, 0.75)  # object/background contrast
    noise_sigma: float = 4.0

    seed: int = 0

    # --- optional per-frame metadata ---
    altitude_range_m: tuple[float, float] = (20.0, 200.0)


def _multioctave_background(rng, h, w, scales) -> np.ndarray:
    """Cheap fractal-ish terrain. numpy only, no cv2/scipy needed."""
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 0.0
    for s in scales:
        gh, gw = max(2, h // s), max(2, w // s)
        grid = rng.random((gh, gw), dtype=np.float32)
        # bilinear upsample via index interpolation
        yi = np.linspace(0, gh - 1, h, dtype=np.float32)
        xi = np.linspace(0, gw - 1, w, dtype=np.float32)
        y0 = np.floor(yi).astype(np.int32)
        x0 = np.floor(xi).astype(np.int32)
        y1 = np.minimum(y0 + 1, gh - 1)
        x1 = np.minimum(x0 + 1, gw - 1)
        wy = (yi - y0)[:, None]
        wx = (xi - x0)[None, :]
        top = grid[y0][:, x0] * (1 - wx) + grid[y0][:, x1] * wx
        bot = grid[y1][:, x0] * (1 - wx) + grid[y1][:, x1] * wx
        acc += (top * (1 - wy) + bot * wy) * s
        weight += s
    acc /= weight
    return acc


def _paint_object(canvas: np.ndarray, cx, cy, bw, bh, colour, contrast):
    """Draw a soft elliptical blob."""
    h, w = canvas.shape[:2]
    rx, ry = max(bw / 2.0, 0.8), max(bh / 2.0, 0.8)
    x0, x1 = int(np.floor(cx - rx)), int(np.ceil(cx + rx)) + 1
    y0, y1 = int(np.floor(cy - ry)), int(np.ceil(cy + ry)) + 1
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, w), min(y1, h)
    if x1 <= x0 or y1 <= y0:
        return
    ys = np.arange(y0, y1)[:, None] + 0.5
    xs = np.arange(x0, x1)[None, :] + 0.5
    d = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2
    alpha = np.clip(1.25 - d, 0.0, 1.0)[..., None] * contrast
    patch = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = patch * (1 - alpha) + np.asarray(
        colour, dtype=np.float32
    ) * alpha


def generate_sample(image_id: int, cfg: SynthConfig, rng) -> Sample:
    h, w = cfg.height, cfg.width
    diag = float(np.hypot(h, w))

    base = _multioctave_background(rng, h, w, cfg.bg_scales)
    tint = rng.uniform(0.75, 1.25, size=3).astype(np.float32)
    img = np.clip(
        (60 + 120 * base)[..., None] * tint[None, None, :], 0, 255
    ).astype(np.float32)

    n_clusters = int(rng.integers(cfg.n_clusters[0], cfg.n_clusters[1] + 1))
    centres = rng.uniform([0.08 * w, 0.08 * h], [0.92 * w, 0.92 * h],
                          size=(n_clusters, 2))
    sigmas = rng.uniform(*cfg.cluster_sigma_frac, size=n_clusters) * diag

    xs, ys = [], []
    for k in range(n_clusters):
        n = int(rng.integers(cfg.objects_per_cluster[0],
                             cfg.objects_per_cluster[1] + 1))
        # anisotropic cluster (roads/shorelines are elongated)
        theta = rng.uniform(0, np.pi)
        sx, sy = sigmas[k], sigmas[k] * rng.uniform(0.15, 1.0)
        local = rng.normal(0, 1, size=(n, 2)) * np.array([sx, sy])
        rot = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
        pts = local @ rot.T + centres[k]
        xs.append(pts[:, 0])
        ys.append(pts[:, 1])

    cx = np.concatenate(xs) if xs else np.zeros(0)
    cy = np.concatenate(ys) if ys else np.zeros(0)

    # Replace a (1 - clustering) fraction with uniformly scattered objects.
    n_total = len(cx)
    n_uniform = int(round((1.0 - cfg.clustering) * n_total))
    if n_uniform > 0:
        idx = rng.choice(n_total, size=n_uniform, replace=False)
        cx[idx] = rng.uniform(0, w, size=n_uniform)
        cy[idx] = rng.uniform(0, h, size=n_uniform)

    keep = (cx >= 2) & (cx < w - 2) & (cy >= 2) & (cy < h - 2)
    cx, cy = cx[keep], cy[keep]
    n = len(cx)

    # Log-uniform sizes -> more very-tiny objects, like AI-TOD.
    lo, hi = cfg.size_px
    size = np.exp(rng.uniform(np.log(lo), np.log(hi), size=n))
    ar = rng.uniform(*cfg.aspect_ratio, size=n)
    bw = size * np.sqrt(ar)
    bh = size / np.sqrt(ar)

    labels = rng.integers(0, cfg.n_classes, size=n)
    contrasts = rng.uniform(*cfg.contrast, size=n)

    order = np.argsort(size)  # draw small first so big ones stay visible
    for i in order:
        colour = _CLASS_COLOURS[int(labels[i]) % len(_CLASS_COLOURS)]
        _paint_object(img, cx[i], cy[i], bw[i], bh[i], colour, contrasts[i])

    img += rng.normal(0, cfg.noise_sigma, size=img.shape).astype(np.float32)
    image = np.clip(img, 0, 255).astype(np.uint8)

    boxes = np.stack(
        [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1
    )
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

    altitude = float(rng.uniform(*cfg.altitude_range_m))
    return Sample(
        image_id=image_id,
        image=image,
        boxes=boxes.astype(np.float64),
        labels=labels.astype(int),
        meta={
            "altitude_m": altitude,
            "n_clusters": n_clusters,
            "contrast": contrasts.astype(np.float64),
            "source": "synthetic",
        },
    )


_CLASS_COLOURS = [
    (235.0, 235.0, 245.0),
    (40.0, 40.0, 55.0),
    (220.0, 160.0, 90.0),
]


class SyntheticAerialDataset:
    """Iterable of :class:`Sample`. Deterministic given ``cfg.seed``."""

    def __init__(self, cfg: SynthConfig | None = None):
        self.cfg = cfg or SynthConfig()

    def __len__(self) -> int:
        return self.cfg.n_images

    def __iter__(self):
        for i in range(self.cfg.n_images):
            yield self[i]

    def __getitem__(self, i: int) -> Sample:
        if not 0 <= i < self.cfg.n_images:
            raise IndexError(i)
        # Per-image seed => sample i is identical no matter how it is accessed.
        rng = np.random.default_rng([self.cfg.seed, i])
        return generate_sample(i, self.cfg, rng)
