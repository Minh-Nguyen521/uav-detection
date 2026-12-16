#!/usr/bin/env python3
"""The one tile grid, shared by every script that cuts or counts tiles."""

from __future__ import annotations

import hashlib

import numpy as np

__all__ = ["tile_grid", "tile_origins", "assert_covers", "image_rng",
           "SAME_GRID_VERSION"]

# Bumped only when the grid definition itself changes, so caches/manifests
# written under the old rule are visibly stale rather than silently wrong.
SAME_GRID_VERSION = 1


def tile_grid(w: int, h: int, tile: int, overlap: float
              ) -> list[tuple[int, int, int, int]]:
    """Uniform tile-px grid over a w x h frame -> xyxy tiles, clipped at edges."""
    step = max(1, int(round(tile * (1.0 - overlap))))
    xs = list(range(0, max(1, w - tile + 1), step))
    ys = list(range(0, max(1, h - tile + 1), step))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in ys for x in xs]


def tile_origins(w: int, h: int, tile: int, overlap: float
                 ) -> tuple[list[int], list[int]]:
    """``(xs, ys)`` of :func:`tile_grid`, for callers that iterate the grid."""
    tiles = tile_grid(w, h, tile, overlap)
    xs = sorted({t[0] for t in tiles})
    ys = sorted({t[1] for t in tiles})
    return xs, ys


def assert_covers(w: int, h: int, tiles: list[tuple[int, int, int, int]],
                  tile: int) -> None:
    """Fail unless the grid leaves no strip of frame uncovered."""
    if not tiles:
        raise ValueError(f"empty grid for {w}x{h} tile={tile}")
    xs0 = min(t[0] for t in tiles)
    ys0 = min(t[1] for t in tiles)
    xs1 = max(t[2] for t in tiles)
    ys1 = max(t[3] for t in tiles)
    if (xs0, ys0) != (0, 0) or xs1 < w or ys1 < h:
        raise ValueError(
            f"grid does not cover the frame: {w}x{h}, tiles span "
            f"({xs0},{ys0})-({xs1},{ys1}) with tile={tile}")


def image_rng(seed: int, stem: str) -> np.random.Generator:
    """Per-image RNG seeded from ``seed`` and the image stem (order-independent)."""
    h = int.from_bytes(
        hashlib.blake2b(stem.encode("utf-8"), digest_size=8).digest(), "big")
    return np.random.default_rng([seed, h])