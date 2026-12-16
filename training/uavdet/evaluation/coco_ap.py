from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import box_area, iou_matrix

__all__ = ["AREA_RANGES", "IOU_THRESHOLDS", "evaluate_ap", "APResult"]

#: (name, (min_sqrt_area, max_sqrt_area)) -- in *pixels*, not area.
AREA_RANGES: dict[str, tuple[float, float]] = {
    "all": (0.0, 1e5),
    "very_tiny": (2.0, 8.0),
    "tiny": (8.0, 16.0),
    "small": (16.0, 32.0),
    "medium": (32.0, 64.0),
    "large": (64.0, 1e5),
}

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
_REC_THRS = np.linspace(0.0, 1.0, 101)


@dataclass
class APResult:
    ap: float                 # AP @ [.5:.95]
    ap50: float
    ap75: float
    ar: float                 # max-recall averaged over IoU thresholds
    n_gt: int
    n_det: int

    def as_dict(self) -> dict:
        return {"AP": self.ap, "AP50": self.ap50, "AP75": self.ap75,
                "AR": self.ar, "n_gt": self.n_gt, "n_det": self.n_det}


def _sqrt_area(boxes) -> np.ndarray:
    return np.sqrt(box_area(boxes))


def _match_image(dt_boxes, dt_scores, gt_boxes, gt_ignore, iou_thrs):
    """Returns (n_thr, n_dt) arrays: matched-gt index (-1 none) and
    whether the match was to an ignored GT."""
    n_dt, n_gt = len(dt_boxes), len(gt_boxes)
    n_t = len(iou_thrs)
    dt_match = np.full((n_t, n_dt), -1, dtype=int)
    dt_ign = np.zeros((n_t, n_dt), dtype=bool)
    if n_dt == 0:
        return dt_match, dt_ign
    if n_gt == 0:
        return dt_match, dt_ign

    order = np.argsort(-dt_scores, kind="stable")
    ious = iou_matrix(dt_boxes[order], gt_boxes)
    # COCO sorts GT so non-ignored come first; matching prefers them.
    gt_order = np.argsort(gt_ignore.astype(int), kind="stable")
    ious = ious[:, gt_order]
    gi = gt_ignore[gt_order]

    for t, thr in enumerate(iou_thrs):
        taken = np.zeros(n_gt, dtype=bool)
        for d in range(n_dt):
            best_iou = min(thr, 1 - 1e-10)
            best = -1
            for g in range(n_gt):
                if taken[g] and not gi[g]:
                    continue
                # once a non-ignored match exists, stop at the first ignored
                if best > -1 and (not gi[best]) and gi[g]:
                    break
                if ious[d, g] < best_iou:
                    continue
                best_iou = ious[d, g]
                best = g
            if best == -1:
                continue
            taken[best] = True
            dt_match[t, order[d]] = int(gt_order[best])
            dt_ign[t, order[d]] = bool(gi[best])
    return dt_match, dt_ign


def evaluate_ap(gt_per_image: list[tuple[np.ndarray, np.ndarray]],
                dt_per_image: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                area_range: tuple[float, float] = (0.0, 1e5),
                class_agnostic: bool = False,
                max_dets: int = 1500) -> APResult:
    """``gt_per_image[i] = (boxes, labels)``; ``dt_per_image[i] = (boxes, scores, labels)``."""
    lo, hi = area_range
    classes = set()
    for gb, gl in gt_per_image:
        classes.update(np.asarray(gl).tolist())
    if not classes:
        return APResult(0.0, 0.0, 0.0, 0.0, 0, 0)
    class_list = [0] if class_agnostic else sorted(classes)

    n_t = len(IOU_THRESHOLDS)
    precisions = np.full((n_t, len(_REC_THRS), len(class_list)), -1.0)
    recalls = np.full((n_t, len(class_list)), -1.0)
    total_gt = total_dt = 0

    for ci, cls in enumerate(class_list):
        all_scores, all_match, all_ign = [], [], []
        npig = 0
        for (gb, gl), (db, ds, dl) in zip(gt_per_image, dt_per_image):
            gb = np.asarray(gb).reshape(-1, 4)
            gl = np.asarray(gl).reshape(-1)
            db = np.asarray(db).reshape(-1, 4)
            ds = np.asarray(ds).reshape(-1)
            dl = np.asarray(dl).reshape(-1)
            if not class_agnostic:
                gm = gl == cls
                dm = dl == cls
                gb, db, ds = gb[gm], db[dm], ds[dm]
            if len(ds) > max_dets:
                k = np.argsort(-ds)[:max_dets]
                db, ds = db[k], ds[k]

            gsz = _sqrt_area(gb)
            g_ign = (gsz < lo) | (gsz >= hi)
            npig += int((~g_ign).sum())
            total_gt += int((~g_ign).sum())
            total_dt += len(ds)

            m, ig = _match_image(db, ds, gb, g_ign, IOU_THRESHOLDS)
            dsz = _sqrt_area(db)
            d_out = (dsz < lo) | (dsz >= hi)
            # unmatched detection outside the area range -> ignore, not FP
            ig = ig | ((m < 0) & d_out[None, :])
            all_scores.append(ds)
            all_match.append(m)
            all_ign.append(ig)

        if npig == 0:
            continue
        scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
        if len(scores) == 0:
            recalls[:, ci] = 0.0
            precisions[:, :, ci] = 0.0
            continue
        match = np.concatenate(all_match, axis=1)
        ign = np.concatenate(all_ign, axis=1)
        order = np.argsort(-scores, kind="stable")
        match = match[:, order]
        ign = ign[:, order]

        for t in range(n_t):
            keep = ~ign[t]
            tp = ((match[t] >= 0) & keep).astype(np.float64)
            fp = ((match[t] < 0) & keep).astype(np.float64)
            tp_c = np.cumsum(tp)
            fp_c = np.cumsum(fp)
            rc = tp_c / npig
            pr = tp_c / np.maximum(tp_c + fp_c, np.finfo(np.float64).eps)
            recalls[t, ci] = rc[-1] if len(rc) else 0.0
            # make precision monotonically decreasing (COCO does this)
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            idx = np.searchsorted(rc, _REC_THRS, side="left")
            q = np.zeros(len(_REC_THRS))
            valid = idx < len(pr)
            q[valid] = pr[idx[valid]]
            precisions[t, :, ci] = q

    def _mean(arr):
        v = arr[arr > -1]
        return float(v.mean()) if v.size else 0.0

    i50 = int(np.argmin(np.abs(IOU_THRESHOLDS - 0.5)))
    i75 = int(np.argmin(np.abs(IOU_THRESHOLDS - 0.75)))
    return APResult(
        ap=_mean(precisions),
        ap50=_mean(precisions[i50]),
        ap75=_mean(precisions[i75]),
        ar=_mean(recalls),
        n_gt=total_gt,
        n_det=total_dt,
    )
