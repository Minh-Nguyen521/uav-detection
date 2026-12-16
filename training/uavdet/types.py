from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Sample:
    """One image plus its ground truth (H,W,3 uint8 image; N,4 xyxy boxes)."""

    image_id: int
    image: np.ndarray
    boxes: np.ndarray
    labels: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass
class Detections:
    """Detector output for one image (or one tile, in tile coordinates)."""

    boxes: np.ndarray            # (N, 4) xyxy
    scores: np.ndarray           # (N,)
    labels: np.ndarray           # (N,)
    tile_ids: np.ndarray | None = None   # (N,) index of the producing tile
    # (N, 4) bool: whether each side of the box is flush against an interior
    # tile edge (object may be truncated).
    edge_flags: np.ndarray | None = None

    def __len__(self) -> int:
        return int(len(self.boxes))

    @staticmethod
    def empty() -> "Detections":
        return Detections(
            boxes=np.zeros((0, 4)),
            scores=np.zeros(0),
            labels=np.zeros(0, dtype=int),
            tile_ids=np.zeros(0, dtype=int),
            edge_flags=np.zeros((0, 4), dtype=bool),
        )

    @staticmethod
    def concat(parts: list["Detections"]) -> "Detections":
        parts = [p for p in parts if len(p) > 0]
        if not parts:
            return Detections.empty()
        return Detections(
            boxes=np.concatenate([p.boxes for p in parts], axis=0),
            scores=np.concatenate([p.scores for p in parts], axis=0),
            labels=np.concatenate([p.labels for p in parts], axis=0),
            tile_ids=np.concatenate(
                [
                    p.tile_ids if p.tile_ids is not None
                    else np.full(len(p), -1, dtype=int)
                    for p in parts
                ],
                axis=0,
            ),
            edge_flags=np.concatenate(
                [
                    p.edge_flags if p.edge_flags is not None
                    else np.zeros((len(p), 4), dtype=bool)
                    for p in parts
                ],
                axis=0,
            ),
        )

    def select(self, idx) -> "Detections":
        idx = np.asarray(idx)
        return Detections(
            boxes=self.boxes[idx],
            scores=self.scores[idx],
            labels=self.labels[idx],
            tile_ids=None if self.tile_ids is None else self.tile_ids[idx],
            edge_flags=None if self.edge_flags is None else self.edge_flags[idx],
        )


@dataclass
class Tile:
    """A detector crop in absolute image coordinates; full-frame passes set ``is_full_image``."""

    x1: int
    y1: int
    x2: int
    y2: int
    is_full_image: bool = False

    @property
    def region(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1
