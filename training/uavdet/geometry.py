from __future__ import annotations

import numpy as np

__all__ = [
    "box_area",
    "box_wh",
    "box_size_px",
    "iou_matrix",
    "ios_matrix",
    "clip_boxes",
    "shift_boxes",
    "visible_fraction",
    "xyxy_to_xywh",
    "xywh_to_xyxy",
]


def _as2d(boxes) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64)
    if b.size == 0:
        return b.reshape(0, 4)
    return b.reshape(-1, 4)


def box_wh(boxes) -> np.ndarray:
    b = _as2d(boxes)
    return np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1)


def box_area(boxes) -> np.ndarray:
    wh = box_wh(boxes)
    return np.clip(wh[:, 0], 0, None) * np.clip(wh[:, 1], 0, None)


def box_size_px(boxes) -> np.ndarray:
    """``sqrt(area)`` -- the scalar "object size in pixels" used by AI-TOD /
    COCO size bins."""
    return np.sqrt(box_area(boxes))


def iou_matrix(a, b) -> np.ndarray:
    """Pairwise IoU. Returns ``(len(a), len(b))``."""
    a = _as2d(a)
    b = _as2d(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    inter = _intersection(a, b)
    area_a = box_area(a)[:, None]
    area_b = box_area(b)[None, :]
    union = area_a + area_b - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out


def ios_matrix(a, b) -> np.ndarray:
    """Intersection over the *smaller* box (SAHI's IOS merge criterion)."""
    a = _as2d(a)
    b = _as2d(b)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    inter = _intersection(a, b)
    smaller = np.minimum(box_area(a)[:, None], box_area(b)[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(smaller > 0, inter / smaller, 0.0)
    return out


def _intersection(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    return wh[..., 0] * wh[..., 1]


def clip_boxes(boxes, region) -> np.ndarray:
    """Clip boxes to ``region = (x1, y1, x2, y2)``."""
    b = _as2d(boxes).copy()
    if len(b) == 0:
        return b
    x1, y1, x2, y2 = region
    b[:, 0] = np.clip(b[:, 0], x1, x2)
    b[:, 1] = np.clip(b[:, 1], y1, y2)
    b[:, 2] = np.clip(b[:, 2], x1, x2)
    b[:, 3] = np.clip(b[:, 3], y1, y2)
    return b


def shift_boxes(boxes, dx: float, dy: float) -> np.ndarray:
    b = _as2d(boxes).copy()
    if len(b) == 0:
        return b
    b[:, [0, 2]] += dx
    b[:, [1, 3]] += dy
    return b


def visible_fraction(boxes, region) -> np.ndarray:
    """Fraction of each box's area that lies inside ``region``."""
    b = _as2d(boxes)
    if len(b) == 0:
        return np.zeros(0)
    area = box_area(b)
    inter = box_area(clip_boxes(b, region))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(area > 0, inter / area, 0.0)


def xyxy_to_xywh(boxes) -> np.ndarray:
    b = _as2d(boxes).copy()
    if len(b) == 0:
        return b
    b[:, 2] -= b[:, 0]
    b[:, 3] -= b[:, 1]
    return b


def xywh_to_xyxy(boxes) -> np.ndarray:
    b = _as2d(boxes).copy()
    if len(b) == 0:
        return b
    b[:, 2] += b[:, 0]
    b[:, 3] += b[:, 1]
    return b
