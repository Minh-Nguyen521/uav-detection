from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .geometry import box_size_px, clip_boxes, shift_boxes, visible_fraction
from .types import Detections, Sample, Tile

__all__ = ["Detector", "MockSizeDetector", "MockDetectorConfig",
           "TorchDetectorAdapter"]


class Detector(ABC):
    """Runs on one crop and returns detections in **absolute image pixels**."""

    #: square network input edge, in pixels
    input_size: int = 640

    #: number of crops sent per forward pass when batching is available
    batch_size: int = 1

    @abstractmethod
    def detect(self, sample: Sample, tile: Tile) -> Detections:
        ...

    def detect_batch(self, sample: Sample, tiles: list[Tile],
                     input_size: int | None = None) -> list[Detections]:
        """Run several tiles through the detector, in order."""
        old = self.input_size
        if input_size is not None and input_size != self.input_size:
            self.input_size = input_size
        try:
            return [self.detect(sample, t) for t in tiles]
        finally:
            self.input_size = old

    def reset_stats(self) -> None:
        pass


@dataclass
class MockDetectorConfig:
    input_size: int = 640

    # Recall logistic in effective object size; s50 is the half-p_max point.
    s50_px: float = 11.0
    tau_px: float = 2.6
    p_max: float = 0.965

    # Below this many effective pixels the object is gone (sub-stride).
    hard_floor_px: float = 2.0

    # FP per forward pass, Poisson. Constant per pass, not per image area.
    fp_per_pass: float = 2.4
    fp_score_beta: float = 5.5      # FP scores ~ Beta(1, beta) -> low
    tp_score_alpha: float = 2.6     # TP scores ~ 1 - Beta(1, alpha) -> high

    # Localisation noise in effective pixels, converted back to image px.
    loc_noise_eff_px: float = 0.55

    truncation_power: float = 1.35
    min_visible_fraction: float = 0.12

    # Per-object contrast sensitivity (synthetic data supplies contrast).
    use_contrast: bool = True
    contrast_ref: float = 0.35

    seed: int = 1234


@dataclass
class _Stats:
    passes: int = 0
    pass_pixels: int = 0            # sum of input_size^2 over passes
    crop_pixels: int = 0            # sum of source crop areas
    per_pass_input: list = field(default_factory=list)


class MockSizeDetector(Detector):
    """Oracle-driven detector simulator with deterministic per-(image, tile) RNG."""

    def __init__(self, cfg: MockDetectorConfig | None = None):
        self.cfg = cfg or MockDetectorConfig()
        self.input_size = self.cfg.input_size
        self.stats = _Stats()

    def reset_stats(self) -> None:
        self.stats = _Stats()

    # -- recall model -----------------------------------------------------
    def p_detect(self, s_eff: np.ndarray) -> np.ndarray:
        c = self.cfg
        p = c.p_max / (1.0 + np.exp(-(s_eff - c.s50_px) / c.tau_px))
        return np.where(s_eff < c.hard_floor_px, 0.0, p)

    def effective_size(self, size_px: np.ndarray, tile: Tile) -> np.ndarray:
        scale = self.input_size / max(tile.width, tile.height)
        return np.asarray(size_px) * scale

    # -- main entry point -------------------------------------------------
    def detect(self, sample: Sample, tile: Tile) -> Detections:
        c = self.cfg
        self.stats.passes += 1
        self.stats.pass_pixels += self.input_size ** 2
        self.stats.crop_pixels += tile.width * tile.height
        self.stats.per_pass_input.append(self.input_size)

        rng = np.random.default_rng(
            [c.seed, sample.image_id, tile.x1, tile.y1, tile.x2, tile.y2]
        )
        region = tile.region
        gt = sample.boxes
        out_boxes, out_scores, out_labels = [], [], []

        if len(gt):
            vis = visible_fraction(gt, region)
            cand = np.flatnonzero(vis >= c.min_visible_fraction)
            if len(cand):
                g = gt[cand]
                vis_c = vis[cand]
                s = box_size_px(g)
                s_eff = self.effective_size(s, tile)
                p = self.p_detect(s_eff)
                p = p * np.power(vis_c, c.truncation_power)

                if c.use_contrast and "contrast" in sample.meta:
                    con = np.asarray(sample.meta["contrast"])[cand]
                    p = p * np.clip(con / c.contrast_ref, 0.25, 1.0)

                hit = rng.random(len(cand)) < p
                gh = g[hit]
                if len(gh):
                    # Report only the *visible* part of the object.
                    rep = clip_boxes(gh, region)
                    s_eff_h = s_eff[hit]
                    sigma_img = (
                        c.loc_noise_eff_px
                        * max(tile.width, tile.height) / self.input_size
                    )
                    jitter = rng.normal(0, sigma_img, size=rep.shape)
                    # Larger objects localise proportionally better.
                    rep = rep + jitter * np.clip(
                        (s_eff_h / c.s50_px)[:, None] ** 0.3, 0.4, 2.0
                    )
                    rep = clip_boxes(rep, region)

                    # Score rises with effective size and visibility.
                    base = 1.0 - rng.beta(1.0, c.tp_score_alpha, size=len(rep))
                    conf = base * np.clip(
                        0.55 + 0.45 * (s_eff_h / (c.s50_px * 1.6)), 0.35, 1.0
                    ) * np.clip(vis_c[hit] ** 0.5, 0.3, 1.0)
                    out_boxes.append(rep)
                    out_scores.append(np.clip(conf, 1e-4, 0.999))
                    out_labels.append(sample.labels[cand][hit])

        # ---- false positives: one Poisson draw per forward pass ----------
        n_fp = rng.poisson(c.fp_per_pass)
        if n_fp:
            fw, fh = tile.width, tile.height
            s_eff_fp = np.exp(rng.uniform(np.log(4.0), np.log(40.0), size=n_fp))
            s_fp = s_eff_fp * max(fw, fh) / self.input_size
            cxf = rng.uniform(tile.x1, tile.x2, size=n_fp)
            cyf = rng.uniform(tile.y1, tile.y2, size=n_fp)
            arf = rng.uniform(0.6, 1.7, size=n_fp)
            wf = s_fp * np.sqrt(arf)
            hf = s_fp / np.sqrt(arf)
            fb = np.stack(
                [cxf - wf / 2, cyf - hf / 2, cxf + wf / 2, cyf + hf / 2], axis=1
            )
            fb = clip_boxes(fb, region)
            fs = rng.beta(1.0, c.fp_score_beta, size=n_fp)
            out_boxes.append(fb)
            out_scores.append(np.clip(fs, 1e-4, 0.999))
            out_labels.append(rng.integers(0, max(1, int(sample.labels.max()) + 1)
                                           if len(sample.labels) else 1,
                                           size=n_fp))

        if not out_boxes:
            det = Detections.empty()
        else:
            det = Detections(
                boxes=np.concatenate(out_boxes, axis=0),
                scores=np.concatenate(out_scores, axis=0),
                labels=np.concatenate(out_labels, axis=0).astype(int),
            )
        det.tile_ids = np.zeros(len(det), dtype=int)
        det.edge_flags = np.zeros((len(det), 4), dtype=bool)
        return det


class TorchDetectorAdapter(Detector):
    """Drop-in point for a real model via ``predict_fn(crop_uint8_hwc) -> (boxes, scores, labels)``."""

    def __init__(self, predict_fn, input_size: int = 640,
                 predict_batch_fn=None, batch_size: int = 1):
        self.predict_fn = predict_fn
        self.predict_batch_fn = predict_batch_fn
        self.input_size = input_size
        self.batch_size = batch_size if predict_batch_fn is not None else 1
        self.stats = _Stats()
        self.names: dict | None = None

    def with_names(self, names: dict) -> "TorchDetectorAdapter":
        self.names = names
        return self

    def reset_stats(self) -> None:
        self.stats = _Stats()

    def _wrap(self, tile: Tile, boxes, scores, labels) -> Detections:
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        boxes = shift_boxes(boxes, tile.x1, tile.y1)
        det = Detections(
            boxes=boxes,
            scores=np.asarray(scores, dtype=np.float64).reshape(-1),
            labels=np.asarray(labels, dtype=int).reshape(-1),
        )
        det.tile_ids = np.zeros(len(det), dtype=int)
        det.edge_flags = np.zeros((len(det), 4), dtype=bool)
        return det

    def detect(self, sample: Sample, tile: Tile) -> Detections:
        self.stats.passes += 1
        self.stats.pass_pixels += self.input_size ** 2
        self.stats.crop_pixels += tile.width * tile.height
        crop = sample.image[tile.y1:tile.y2, tile.x1:tile.x2]
        boxes, scores, labels = self.predict_fn(crop)
        return self._wrap(tile, boxes, scores, labels)

    def detect_batch(self, sample: Sample, tiles: list[Tile],
                     input_size: int | None = None) -> list[Detections]:
        if self.predict_batch_fn is None or len(tiles) <= 1:
            return super().detect_batch(sample, tiles, input_size)
        old = self.input_size
        if input_size is not None:
            self.input_size = input_size
        try:
            crops = [sample.image[t.y1:t.y2, t.x1:t.x2] for t in tiles]
            self.stats.passes += len(tiles)
            self.stats.pass_pixels += self.input_size ** 2 * len(tiles)
            self.stats.crop_pixels += sum(t.width * t.height for t in tiles)
            out = self.predict_batch_fn(crops)
            return [self._wrap(t, b, s, l) for t, (b, s, l) in zip(tiles, out)]
        finally:
            self.input_size = old


def sizes_for_recall(detector: MockSizeDetector, targets=(0.5, 0.8, 0.9)):
    """Utility: effective size at which the mock reaches each target recall."""
    c = detector.cfg
    out = {}
    for t in targets:
        if t >= c.p_max:
            out[t] = math.inf
            continue
        out[t] = c.s50_px - c.tau_px * math.log(c.p_max / t - 1.0)
    return out
