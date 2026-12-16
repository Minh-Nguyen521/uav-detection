from __future__ import annotations

from dataclasses import dataclass

from ..types import Sample, Tile

__all__ = ["UniformTilingConfig", "uniform_tiles", "plan_uniform"]


@dataclass
class UniformTilingConfig:
    tile_size: int = 256
    overlap_ratio: float = 0.2
    include_full_image: bool = False
    name: str = "uniform"


def _starts(extent: int, tile: int, stride: int) -> list[int]:
    """1-D slice starts covering ``[0, extent)``; last slice snaps flush right."""
    if extent <= tile:
        return [0]
    out = list(range(0, extent - tile + 1, stride))
    if out[-1] + tile < extent:
        out.append(extent - tile)
    return out


def uniform_tiles(width: int, height: int,
                  cfg: UniformTilingConfig) -> list[Tile]:
    tile = cfg.tile_size
    stride = max(1, int(round(tile * (1.0 - cfg.overlap_ratio))))
    tw = min(tile, width)
    th = min(tile, height)
    tiles: list[Tile] = []
    if cfg.include_full_image:
        tiles.append(Tile(0, 0, width, height, is_full_image=True))
    for y in _starts(height, th, stride):
        for x in _starts(width, tw, stride):
            tiles.append(Tile(x, y, x + tw, y + th))
    return tiles


def plan_uniform(sample: Sample, cfg: UniformTilingConfig) -> list[Tile]:
    return uniform_tiles(sample.width, sample.height, cfg)
