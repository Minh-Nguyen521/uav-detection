from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .cost import CostModel, CostReport
from .detector import Detector
from .geometry import shift_boxes
from .tiling.density import DATConfig, plan_dat, region_coverage
from .tiling.merge import MergeConfig, merge_detections, tag_edge_flags
from .tiling.uniform import UniformTilingConfig, plan_uniform
from .types import Detections, Sample, Tile
from .evaluation.metrics import (ErrorBreakdown, error_decomposition,
                                 merge_breakdowns, recall_at_fppi,
                                 size_stratified_ap)

__all__ = ["Policy", "UniformPolicy", "DATPolicy", "FullFramePolicy",
           "run_policy", "PolicyResult"]


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
class Policy:
    name: str = "policy"

    def plan(self, sample: Sample, detector: Detector):
        """Return ``(tiles, coarse_flags, extra)``; run any coarse pass here."""
        raise NotImplementedError


class FullFramePolicy(Policy):
    """No tiling: one pass on the downscaled whole frame. The floor."""

    def __init__(self, input_size: int = 640, name: str = "full_frame"):
        self.input_size = input_size
        self.name = name

    def plan(self, sample: Sample, detector: Detector):
        t = Tile(0, 0, sample.width, sample.height, is_full_image=True)
        return [t], [False], {"inputs": [self.input_size],
                              "precomputed": {}}


class UniformPolicy(Policy):
    """SAHI-equivalent."""

    def __init__(self, cfg: UniformTilingConfig, input_size: int = 640):
        self.cfg = cfg
        self.input_size = input_size
        self.name = cfg.name

    def plan(self, sample: Sample, detector: Detector):
        tiles = plan_uniform(sample, self.cfg)
        return tiles, [False] * len(tiles), {
            "inputs": [self.input_size] * len(tiles), "precomputed": {}}


class DATPolicy(Policy):
    """Density-Adaptive Tiling."""

    def __init__(self, cfg: DATConfig):
        self.cfg = cfg
        self.name = cfg.name

    def plan(self, sample: Sample, detector: Detector):
        p = plan_dat(sample, detector, self.cfg)
        inputs = [self.cfg.coarse_input] + \
                 [self.cfg.input_size] * p.n_fine_tiles
        flags = [True] + [False] * p.n_fine_tiles
        return p.tiles, flags, {
            "inputs": inputs,
            # The coarse pass was already executed inside plan_dat; reuse its
            # result rather than paying for it twice.
            "precomputed": {0: p.coarse_detections},
            "dat_plan": p,
            "coverage": region_coverage(sample, p),
        }


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------
@dataclass
class PolicyResult:
    name: str
    cost: CostReport
    ap: dict
    fppi: dict
    errors: ErrorBreakdown
    tiles_per_image: float
    coverage: float | None
    gt: list = field(default_factory=list)
    dt: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def summary_row(self) -> dict:
        pi = self.cost.per_image()
        row = {
            "policy": self.name,
            "AP": self.ap["all"].ap,
            "AP50": self.ap["all"].ap50,
            "AP_vt": self.ap["very_tiny"].ap,
            "AP_t": self.ap["tiny"].ap,
            "AP_s": self.ap["small"].ap,
            "AP_m": self.ap["medium"].ap,
            "tiles/img": self.tiles_per_image,
            "MPx_in/img": pi["megapixels_in_per_image"],
            "GFLOPs/img": pi["gflops_per_image"],
            "ms/img": pi["wall_ms_per_image"],
            "coarse_share": pi["coarse_share_of_cost"],
        }
        row.update(self.fppi)
        row["recall@IoU50"] = self.errors.as_dict()["recall"]
        if self.coverage is not None:
            row["tile_coverage"] = self.coverage
        return row


def run_policy(dataset: Iterable[Sample], detector: Detector, policy: Policy,
               merge_cfg: MergeConfig | None = None,
               cost_model: CostModel | None = None,
               fppi_targets=(0.1, 0.5, 1.0),
               class_agnostic_ap: bool = False,
               collect_errors: bool = True) -> PolicyResult:
    merge_cfg = merge_cfg or MergeConfig()
    cost_model = cost_model or CostModel()

    gt_all, dt_all = [], []
    breakdowns: list[ErrorBreakdown] = []
    all_inputs: list[int] = []
    all_coarse: list[bool] = []
    n_tiles_total = 0
    n_images = 0
    coverages: list[float] = []
    wall = 0.0

    for sample in dataset:
        n_images += 1
        t0 = time.perf_counter()
        tiles, coarse_flags, extra = policy.plan(sample, detector)
        inputs = extra["inputs"]
        pre = extra.get("precomputed", {})

        parts: list[Detections] = []
        batch = getattr(detector, "batch_size", 1) or 1
        # Batch only contiguous fine tiles with the same charged input size.
        run: list[tuple[int, Tile, int]] = []  # (index, tile, input)
        runs: list[list[tuple[int, Tile, int]]] = []

        def flush_run():
            if run:
                runs.append(run[:])
                run.clear()

        for i, (tile, inp) in enumerate(zip(tiles, inputs)):
            if i in pre:
                flush_run()
                det = pre[i]
                # already executed inside plan(); count it, do not rerun
                det = Detections(
                    boxes=det.boxes.copy(), scores=det.scores.copy(),
                    labels=det.labels.copy(),
                    tile_ids=np.full(len(det), i, dtype=int),
                    edge_flags=tag_edge_flags(det, tile, sample.width,
                                              sample.height,
                                              merge_cfg.edge_margin_px),
                )
                parts.append(det)
                continue
            if run and (run[-1][2] != inp or len(run) >= batch):
                flush_run()
            run.append((i, tile, inp))
        flush_run()

        for chunk in runs:
            tile_list = [t for _, t, _ in chunk]
            inp = chunk[0][2]
            dets = detector.detect_batch(sample, tile_list, input_size=inp)
            for (i, tile, _), det in zip(chunk, dets):
                det = Detections(
                    boxes=det.boxes.copy(), scores=det.scores.copy(),
                    labels=det.labels.copy(),
                    tile_ids=np.full(len(det), i, dtype=int),
                    edge_flags=tag_edge_flags(det, tile, sample.width,
                                              sample.height,
                                              merge_cfg.edge_margin_px),
                )
                parts.append(det)

        raw = Detections.concat(parts)
        merged = merge_detections(raw, merge_cfg)
        wall += (time.perf_counter() - t0) * 1000.0

        all_inputs.extend(inputs)
        all_coarse.extend(coarse_flags)
        n_tiles_total += sum(1 for f in coarse_flags if not f)
        if "coverage" in extra:
            coverages.append(extra["coverage"])

        gt_all.append((sample.boxes, sample.labels))
        dt_all.append((merged.boxes, merged.scores, merged.labels))

        if collect_errors:
            fine_tiles = [t for t, f in zip(tiles, coarse_flags) if not f]
            breakdowns.append(
                error_decomposition(sample.boxes, sample.labels, fine_tiles,
                                    raw, merged))

    cost = cost_model.report(all_inputs, all_coarse, wall, n_images)
    ap = size_stratified_ap(gt_all, dt_all, class_agnostic=class_agnostic_ap,
                            bins=("all", "very_tiny", "tiny", "small",
                                  "medium", "large"))
    fppi = recall_at_fppi(gt_all, dt_all, fppi_targets=fppi_targets)

    return PolicyResult(
        name=policy.name,
        cost=cost,
        ap=ap,
        fppi=fppi.as_dict(),
        errors=merge_breakdowns(breakdowns) if breakdowns else ErrorBreakdown(),
        tiles_per_image=n_tiles_total / max(1, n_images),
        coverage=float(np.mean(coverages)) if coverages else None,
        gt=gt_all,
        dt=dt_all,
    )
