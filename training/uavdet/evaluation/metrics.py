from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry import box_size_px, iou_matrix
from .coco_ap import AREA_RANGES, APResult, evaluate_ap

__all__ = ["recall_at_fppi", "size_stratified_ap", "error_decomposition",
           "FPPIResult", "ErrorBreakdown"]


@dataclass
class FPPIResult:
    fppi_targets: list[float]
    recalls: list[float]
    score_thresholds: list[float]

    def as_dict(self) -> dict:
        return {f"recall@{f}FPPI": r
                for f, r in zip(self.fppi_targets, self.recalls)}


def recall_at_fppi(gt_per_image, dt_per_image,
                   fppi_targets=(0.1, 0.5, 1.0),
                   iou_thresh: float = 0.5,
                   area_range: tuple[float, float] = (0.0, 1e5),
                   class_agnostic: bool = True) -> FPPIResult:
    """Recall at each mean-false-positives-per-image target (SAR headline metric)."""
    lo, hi = area_range
    n_images = len(gt_per_image)
    scores, is_tp = [], []
    n_pos = 0

    for (gb, gl), (db, ds, dl) in zip(gt_per_image, dt_per_image):
        gb = np.asarray(gb).reshape(-1, 4)
        gl = np.asarray(gl).reshape(-1)
        db = np.asarray(db).reshape(-1, 4)
        ds = np.asarray(ds).reshape(-1)
        dl = np.asarray(dl).reshape(-1)

        gsz = box_size_px(gb)
        g_keep = (gsz >= lo) & (gsz < hi)
        n_pos += int(g_keep.sum())

        if len(ds) == 0:
            continue
        order = np.argsort(-ds)
        db, ds, dl = db[order], ds[order], dl[order]
        taken = np.zeros(len(gb), dtype=bool)
        ious = iou_matrix(db, gb) if len(gb) else np.zeros((len(db), 0))

        for d in range(len(db)):
            best, best_iou = -1, iou_thresh
            for g in range(len(gb)):
                if taken[g]:
                    continue
                if not class_agnostic and gl[g] != dl[d]:
                    continue
                if ious[d, g] >= best_iou:
                    best_iou = ious[d, g]
                    best = g
            if best >= 0:
                taken[best] = True
                if g_keep[best]:
                    scores.append(ds[d])
                    is_tp.append(1)
                # matched an out-of-range GT -> ignore entirely
            else:
                dsz = box_size_px(db[d:d + 1])[0]
                if lo <= dsz < hi:
                    scores.append(ds[d])
                    is_tp.append(0)

    if n_pos == 0 or not scores:
        return FPPIResult(list(fppi_targets), [0.0] * len(fppi_targets),
                          [1.0] * len(fppi_targets))

    scores = np.asarray(scores)
    is_tp = np.asarray(is_tp)
    order = np.argsort(-scores)
    scores, is_tp = scores[order], is_tp[order]
    tp_c = np.cumsum(is_tp)
    fp_c = np.cumsum(1 - is_tp)
    recall = tp_c / n_pos
    fppi = fp_c / max(1, n_images)

    recalls, thrs = [], []
    for target in fppi_targets:
        ok = np.flatnonzero(fppi <= target)
        if len(ok) == 0:
            recalls.append(0.0)
            thrs.append(float(scores[0]))
        else:
            i = ok[-1]
            recalls.append(float(recall[i]))
            thrs.append(float(scores[i]))
    return FPPIResult(list(fppi_targets), recalls, thrs)


def size_stratified_ap(gt_per_image, dt_per_image,
                       bins=("all", "very_tiny", "tiny", "small", "medium"),
                       class_agnostic: bool = False,
                       max_dets: int = 1500) -> dict[str, APResult]:
    return {
        name: evaluate_ap(gt_per_image, dt_per_image,
                          area_range=AREA_RANGES[name],
                          class_agnostic=class_agnostic, max_dets=max_dets)
        for name in bins
    }


@dataclass
class ErrorBreakdown:
    total_gt: int = 0
    detected: int = 0
    not_covered: int = 0
    not_proposed: int = 0
    lost_in_merge: int = 0
    poor_localisation: int = 0
    misclassified: int = 0
    by_size: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        n = max(1, self.total_gt)
        return {
            "total_gt": self.total_gt,
            "recall": self.detected / n,
            "miss_not_covered": self.not_covered / n,
            "miss_not_proposed": self.not_proposed / n,
            "miss_lost_in_merge": self.lost_in_merge / n,
            "miss_poor_localisation": self.poor_localisation / n,
            "miss_misclassified": self.misclassified / n,
        }


def error_decomposition(sample_boxes, sample_labels, tiles, raw_det,
                        merged_det, iou_thresh: float = 0.5,
                        loose_iou: float = 0.1) -> ErrorBreakdown:
    """Attribute every missed GT instance to a pipeline stage (fine tiles only)."""
    out = ErrorBreakdown()
    gb = np.asarray(sample_boxes).reshape(-1, 4)
    gl = np.asarray(sample_labels).reshape(-1)
    out.total_gt = len(gb)
    if len(gb) == 0:
        return out

    cx = (gb[:, 0] + gb[:, 2]) / 2
    cy = (gb[:, 1] + gb[:, 3]) / 2
    covered = np.zeros(len(gb), dtype=bool)
    for t in tiles:
        covered |= (cx >= t.x1) & (cx < t.x2) & (cy >= t.y1) & (cy < t.y2)

    iou_raw = (iou_matrix(gb, raw_det.boxes) if len(raw_det)
               else np.zeros((len(gb), 0)))
    iou_mrg = (iou_matrix(gb, merged_det.boxes) if len(merged_det)
               else np.zeros((len(gb), 0)))

    sizes = box_size_px(gb)
    per_bin: dict[str, dict[str, int]] = {}

    for i in range(len(gb)):
        # bin name for stratification
        bname = "large"
        for name, (lo, hi) in AREA_RANGES.items():
            if name in ("all", "large"):
                continue
            if lo <= sizes[i] < hi:
                bname = name
                break
        slot = per_bin.setdefault(
            bname, dict(total=0, detected=0, not_covered=0, not_proposed=0,
                        lost_in_merge=0, poor_localisation=0, misclassified=0))
        slot["total"] += 1

        def bump(key):
            setattr(out, key, getattr(out, key) + 1)
            slot[key] += 1

        good_m = np.flatnonzero(iou_mrg[i] >= iou_thresh) if iou_mrg.shape[1] \
            else np.zeros(0, dtype=int)
        if len(good_m):
            if (merged_det.labels[good_m] == gl[i]).any():
                bump("detected")
            else:
                bump("misclassified")
            continue

        if not covered[i]:
            bump("not_covered")
            continue

        good_r = np.flatnonzero(iou_raw[i] >= iou_thresh) if iou_raw.shape[1] \
            else np.zeros(0, dtype=int)
        if len(good_r):
            bump("lost_in_merge")
            continue

        loose = (np.flatnonzero(iou_mrg[i] >= loose_iou)
                 if iou_mrg.shape[1] else np.zeros(0, dtype=int))
        if len(loose):
            bump("poor_localisation")
        else:
            bump("not_proposed")

    out.by_size = per_bin
    return out


def merge_breakdowns(parts: list[ErrorBreakdown]) -> ErrorBreakdown:
    total = ErrorBreakdown()
    agg: dict[str, dict[str, int]] = {}
    for p in parts:
        for f in ("total_gt", "detected", "not_covered", "not_proposed",
                  "lost_in_merge", "poor_localisation", "misclassified"):
            setattr(total, f, getattr(total, f) + getattr(p, f))
        for bname, slot in p.by_size.items():
            tgt = agg.setdefault(bname, dict.fromkeys(slot, 0))
            for k, v in slot.items():
                tgt[k] = tgt.get(k, 0) + v
    total.by_size = agg
    return total
