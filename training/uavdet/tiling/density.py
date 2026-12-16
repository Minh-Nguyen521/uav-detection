from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..detector import Detector
from ..types import Detections, Sample, Tile

__all__ = ["DATConfig", "DensityMap", "DATPlan", "plan_dat",
           "plan_from_density", "build_density_map"]


@dataclass
class DATConfig:
    # --- coarse pass ---
    coarse_input: int = 640         # network input edge for the coarse pass
    coarse_score_thresh: float = 0.05

    # --- density map ---
    grid_cell_px: int = 32          # image pixels per density-map cell
    smooth_sigma_cells: float = 1.6

    # --- region selection (Section 3.4.1, Equation 3.3) ---
    # Select tile T iff s(T) >= tau; None falls back to the legacy rule below.
    tau: float | None = None
    # s(T) aggregation: "sum", "mean" or "clipped_sum" (cap: clip_cap).
    aggregation: str = "sum"
    clip_cap: float = 1.0          # per-cell cap for "clipped_sum"
    # Legacy fallback when tau is None.
    rel_thresh: float = 0.10
    abs_thresh: float = 0.02
    dilate_cells: int = 2           # 3x3-element dilation iterations (Sec 3.4.2)
    min_region_cells: int = 1

    # --- tile sizing (Section 3.2.2) ---
    input_size: int = 640           # detector network input for fine passes
    target_eff_px: float = 32.0      # t_target in Section 3.2.2
    allowed_tile_sizes: tuple[int, ...] = (256, 384, 512)
    size_bias: float = 0.72         # coarse-detector size estimates run high;
                                    # 1.0 for the trained density network
    default_obj_px: float = 12.0    # fallback when a region has no size info
    tile_overlap: float = 0.2

    # "cell_mask" (default) drops tiles with no selected cell, materially
    # cheaper than tiling whole component bounding boxes ("region_bbox").
    tile_selection: str = "cell_mask"
    min_selected_cell_frac: float = 0.0   # >0 demands a denser tile

    # --- budget / safety ---
    max_tiles: int | None = None    # hard cap on fine passes per image
    explore_stride_tiles: int = 0   # sparse scan of unselected area (0 = off)
    explore_tile_size: int = 768

    name: str = "dat"


@dataclass
class DensityMap:
    density: np.ndarray             # (gh, gw) float, smoothed score mass
    scale: np.ndarray               # (gh, gw) float, mean object px (0 = unknown)
    cell_px: int
    width: int
    height: int

    def cell_to_px(self, cy: int, cx: int) -> tuple[int, int, int, int]:
        x1 = cx * self.cell_px
        y1 = cy * self.cell_px
        return (x1, y1, min(x1 + self.cell_px, self.width),
                min(y1 + self.cell_px, self.height))


@dataclass
class DATPlan:
    tiles: list[Tile]               # includes the coarse pass as tiles[0]
    coarse_tile: Tile
    coarse_detections: Detections
    density: DensityMap
    regions: list[tuple[int, int, int, int]]   # px boxes actually tiled
    mask: np.ndarray                # (gh, gw) bool, selected cells
    n_fine_tiles: int


def build_density_map(sample: Sample, det: Detections,
                      cfg: DATConfig) -> DensityMap:
    """Splat detections into a (score-weighted) density grid + a scale grid."""
    cell = cfg.grid_cell_px
    gw = max(1, int(np.ceil(sample.width / cell)))
    gh = max(1, int(np.ceil(sample.height / cell)))
    dens = np.zeros((gh, gw), dtype=np.float64)
    scale_num = np.zeros((gh, gw), dtype=np.float64)
    scale_den = np.zeros((gh, gw), dtype=np.float64)

    if len(det):
        keep = det.scores >= cfg.coarse_score_thresh
        b = det.boxes[keep]
        s = det.scores[keep]
        if len(b):
            cx = np.clip(((b[:, 0] + b[:, 2]) / 2 / cell).astype(int), 0, gw - 1)
            cy = np.clip(((b[:, 1] + b[:, 3]) / 2 / cell).astype(int), 0, gh - 1)
            size = np.sqrt(np.clip((b[:, 2] - b[:, 0]), 0, None)
                           * np.clip((b[:, 3] - b[:, 1]), 0, None))
            np.add.at(dens, (cy, cx), s)
            np.add.at(scale_num, (cy, cx), size * s)
            np.add.at(scale_den, (cy, cx), s)

    dens = ndimage.gaussian_filter(dens, cfg.smooth_sigma_cells, mode="nearest")
    # Smooth the scale map the same way, then normalise -- a
    # score-weighted local mean of detected object size.
    sn = ndimage.gaussian_filter(scale_num, cfg.smooth_sigma_cells,
                                 mode="nearest")
    sd = ndimage.gaussian_filter(scale_den, cfg.smooth_sigma_cells,
                                 mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(sd > 1e-9, sn / sd, 0.0)

    return DensityMap(density=dens, scale=scale, cell_px=cell,
                      width=sample.width, height=sample.height)


def _cell_starts(extent: int, tile: int, stride: int) -> list[int]:
    """1-D candidate-tile start positions, in cells, over [0, extent)."""
    if extent <= tile:
        return [0]
    out = list(range(0, extent - tile + 1, stride))
    if out[-1] + tile < extent:
        out.append(extent - tile)
    return out


def _select_mask(dmap: DensityMap, cfg: DATConfig) -> np.ndarray:
    """Selected-cell mask (Section 3.4.1, Equation 3.3, + Section 3.4.2)."""
    d = dmap.density
    gh, gw = d.shape

    if cfg.tau is not None:
        if cfg.aggregation not in ("sum", "mean", "clipped_sum"):
            raise ValueError(f"unknown aggregation {cfg.aggregation!r}")
        # Candidate tiles on the uniform grid, sized after the smallest
        # allowed tile size and stepped with the configured overlap.
        t = min(cfg.allowed_tile_sizes)
        nt = max(1, int(round(t / dmap.cell_px)))
        stride = max(1, int(round(nt * (1.0 - cfg.tile_overlap))))

        mask = np.zeros((gh, gw), dtype=bool)
        for y0 in _cell_starts(gh, min(nt, gh), stride):
            for x0 in _cell_starts(gw, min(nt, gw), stride):
                y1 = min(y0 + nt, gh)
                x1 = min(x0 + nt, gw)
                sub = d[y0:y1, x0:x1]
                if cfg.aggregation == "sum":
                    s = float(sub.sum())
                elif cfg.aggregation == "mean":
                    s = float(sub.mean()) if sub.size else 0.0
                else:  # clipped_sum
                    s = float(np.minimum(sub, cfg.clip_cap).sum())
                if s >= cfg.tau:
                    mask[y0:y1, x0:x1] = True
    else:
        # Legacy fallback (only when tau is None).
        peak = float(d.max()) if d.size else 0.0
        thr = max(cfg.abs_thresh, cfg.rel_thresh * peak)
        mask = d > thr

    # Safety margin: dilate the marked mask by d = dilate_cells iterations
    # of a 3x3 structuring element (Section 3.4.2).
    if cfg.dilate_cells > 0 and mask.any():
        mask = ndimage.binary_dilation(
            mask, structure=np.ones((3, 3), bool), iterations=cfg.dilate_cells)
    return mask


def _region_tile_size(dmap: DensityMap, sl, cfg: DATConfig) -> int:
    """Tile edge, in image pixels, for the region covered by slice ``sl``.

    Section 3.2.2: pick the largest allowed $t$ with
    $\\bar{s} \\cdot \\text{input\\_size} / t \\ge t_{\\mathrm{target}}$,
    falling back to the smallest allowed size when none qualifies.
    """
    sub_scale = dmap.scale[sl]
    sub_dens = dmap.density[sl]
    valid = sub_scale > 0
    if valid.any():
        w = sub_dens[valid]
        est = float(np.average(sub_scale[valid], weights=w)) if w.sum() > 0 \
            else float(sub_scale[valid].mean())
    else:
        est = cfg.default_obj_px
    est = max(1.5, est * cfg.size_bias)

    sizes = sorted(cfg.allowed_tile_sizes)
    for t in reversed(sizes):
        if est * cfg.input_size / t >= cfg.target_eff_px:
            return int(t)
    return int(sizes[0])


def _cover_region(x1, y1, x2, y2, tile: int, overlap: float,
                  W: int, H: int) -> list[Tile]:
    """Tile an axis-aligned region, snapping flush at its far edges."""
    stride = max(1, int(round(tile * (1.0 - overlap))))
    out: list[Tile] = []
    rw, rh = x2 - x1, y2 - y1
    tw, th = min(tile, W), min(tile, H)

    def starts(origin, extent, t, limit):
        if extent <= t:
            s0 = int(np.clip(origin + (extent - t) // 2, 0, max(0, limit - t)))
            return [s0]
        s = list(range(origin, origin + extent - t + 1, stride))
        if s[-1] + t < origin + extent:
            s.append(origin + extent - t)
        return [int(np.clip(v, 0, max(0, limit - t))) for v in s]

    for y in starts(y1, rh, th, H):
        for x in starts(x1, rw, tw, W):
            out.append(Tile(x, y, min(x + tw, W), min(y + th, H)))
    # de-duplicate (clipping can collapse neighbours)
    seen, uniq = set(), []
    for t in out:
        if t.region not in seen:
            seen.add(t.region)
            uniq.append(t)
    return uniq


def plan_dat(sample: Sample, detector: Detector, cfg: DATConfig) -> DATPlan:
    """Run the coarse pass and return the full tiling plan (coarse tile included)."""
    coarse_tile = Tile(0, 0, sample.width, sample.height, is_full_image=True)

    prev_input = detector.input_size
    detector.input_size = cfg.coarse_input
    try:
        coarse_det = detector.detect(sample, coarse_tile)
    finally:
        detector.input_size = prev_input

    dmap = build_density_map(sample, coarse_det, cfg)
    return plan_from_density(sample, dmap, cfg, coarse_tile, coarse_det)


def plan_from_density(sample: Sample, dmap: DensityMap, cfg: DATConfig,
                      coarse_tile: Tile | None = None,
                      coarse_det: Detections | None = None) -> DATPlan:
    """Plan tiles from an already computed density map (coarse_tile=None -> fine tiles only)."""
    if coarse_det is None:
        coarse_det = Detections(boxes=np.zeros((0, 4), dtype=np.float64),
                                scores=np.zeros(0, dtype=np.float64),
                                labels=np.zeros(0, dtype=np.int64))
    mask = _select_mask(dmap, cfg)

    regions_px: list[tuple[int, int, int, int]] = []
    fine: list[Tile] = []

    if mask.any():
        lab, n = ndimage.label(mask)
        slices = ndimage.find_objects(lab)
        comps = []
        for i, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            n_cells = int((lab[sl] == i).sum())
            if n_cells < cfg.min_region_cells:
                continue
            mass = float(dmap.density[sl][lab[sl] == i].sum())
            comps.append((mass, sl))
        comps.sort(key=lambda t: -t[0])   # densest first, for budgeting

        cell = dmap.cell_px
        for mass, sl in comps:
            y1 = sl[0].start * cell
            y2 = min(sl[0].stop * cell, sample.height)
            x1 = sl[1].start * cell
            x2 = min(sl[1].stop * cell, sample.width)
            tile = _region_tile_size(dmap, sl, cfg)
            tiles = _cover_region(x1, y1, x2, y2, tile, cfg.tile_overlap,
                                  sample.width, sample.height)
            if cfg.tile_selection == "cell_mask":
                tiles = _keep_covering_tiles(tiles, mask, dmap.cell_px, cfg)
                if not tiles:
                    continue
            if cfg.max_tiles is not None and len(fine) + len(tiles) > cfg.max_tiles:
                room = cfg.max_tiles - len(fine)
                if room <= 0:
                    break
                tiles = tiles[:room]
            regions_px.append((x1, y1, x2, y2))
            fine.extend(tiles)
            if cfg.max_tiles is not None and len(fine) >= cfg.max_tiles:
                break

    # Optional sparse exploration of unselected area, in case the coarse
    # pass missed a cluster outright.
    if cfg.explore_stride_tiles > 0:
        fine.extend(_explore_tiles(sample, mask, dmap, cfg, fine))

    # de-duplicate across regions (dilated components can overlap)
    seen, uniq = set(), []
    for t in fine:
        if t.region not in seen:
            seen.add(t.region)
            uniq.append(t)
    fine = uniq

    return DATPlan(
        tiles=([coarse_tile] if coarse_tile is not None else []) + fine,
        coarse_tile=coarse_tile,
        coarse_detections=coarse_det,
        density=dmap,
        regions=regions_px,
        mask=mask,
        n_fine_tiles=len(fine),
    )


def _keep_covering_tiles(tiles: list[Tile], mask: np.ndarray, cell: int,
                         cfg: DATConfig) -> list[Tile]:
    """Drop tiles whose footprint holds no (or too little) selected density."""
    gh, gw = mask.shape
    out = []
    for t in tiles:
        cy0 = min(max(t.y1 // cell, 0), gh - 1)
        cy1 = min(max(int(np.ceil(t.y2 / cell)), cy0 + 1), gh)
        cx0 = min(max(t.x1 // cell, 0), gw - 1)
        cx1 = min(max(int(np.ceil(t.x2 / cell)), cx0 + 1), gw)
        sub = mask[cy0:cy1, cx0:cx1]
        if sub.size == 0:
            continue
        if cfg.min_selected_cell_frac > 0:
            if sub.mean() < cfg.min_selected_cell_frac:
                continue
        elif not sub.any():
            continue
        out.append(t)
    return out


def _explore_tiles(sample: Sample, mask: np.ndarray, dmap: DensityMap,
                   cfg: DATConfig, already: list[Tile]) -> list[Tile]:
    """Pick up to ``explore_stride_tiles`` big tiles over unselected area,
    spread out by a farthest-point-ish greedy on a coarse candidate grid."""
    t = min(cfg.explore_tile_size, sample.width, sample.height)
    stride = t
    cands = []
    for y in range(0, max(1, sample.height - t + 1), stride):
        for x in range(0, max(1, sample.width - t + 1), stride):
            cy0, cy1 = y // dmap.cell_px, min(
                (y + t) // dmap.cell_px + 1, mask.shape[0])
            cx0, cx1 = x // dmap.cell_px, min(
                (x + t) // dmap.cell_px + 1, mask.shape[1])
            covered = mask[cy0:cy1, cx0:cx1].mean() if mask.size else 0.0
            if covered < 0.5:
                cands.append((covered, Tile(x, y, min(x + t, sample.width),
                                            min(y + t, sample.height))))
    cands.sort(key=lambda c: c[0])
    have = {tl.region for tl in already}
    out = []
    for _, tl in cands:
        if tl.region in have:
            continue
        out.append(tl)
        have.add(tl.region)
        if len(out) >= cfg.explore_stride_tiles:
            break
    return out


def region_coverage(sample: Sample, plan: DATPlan) -> float:
    """Fraction of GT instances inside some planned fine tile (DAT's recall ceiling)."""
    if len(sample.boxes) == 0:
        return 1.0
    cx = (sample.boxes[:, 0] + sample.boxes[:, 2]) / 2
    cy = (sample.boxes[:, 1] + sample.boxes[:, 3]) / 2
    hit = np.zeros(len(cx), dtype=bool)
    for t in plan.tiles:
        if t.is_full_image:
            continue
        hit |= (cx >= t.x1) & (cx < t.x2) & (cy >= t.y1) & (cy < t.y2)
    return float(hit.mean())
