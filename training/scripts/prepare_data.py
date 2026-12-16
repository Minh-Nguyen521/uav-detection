#!/usr/bin/env python3
"""Convert VisDrone-DET to COCO and measure object-size/empty-tile statistics."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import _bootstrap as B

B.require("PIL", "pip install pillow")

from uavdet.adapters.visdrone import (VISDRONE_CLASSES,  # noqa: E402
                                      parse_visdrone_annotation,
                                      visdrone_to_coco)

SPLIT_DIRS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test-dev": "VisDrone2019-DET-test-dev",
}

# AI-TOD absolute-size bins, in pixels (sqrt of box area).
SIZE_BINS = [("very_tiny", 2, 8), ("tiny", 8, 16),
             ("small", 16, 32), ("medium", 32, 64), ("large", 64, np.inf)]


def empty_tile_fraction(boxes: np.ndarray, w: int, h: int,
                        tile: int, overlap: float) -> tuple[int, int]:
    """(tiles containing >=1 object, total tiles) for a uniform grid."""
    step = max(1, int(round(tile * (1.0 - overlap))))
    xs = list(range(0, max(1, w - tile + 1), step))
    ys = list(range(0, max(1, h - tile + 1), step))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))

    if len(boxes) == 0:
        return 0, len(xs) * len(ys)

    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    occupied = 0
    for y in ys:
        in_y = (cy >= y) & (cy < y + tile)
        if not in_y.any():
            continue
        for x in xs:
            if ((cx >= x) & (cx < x + tile) & in_y).any():
                occupied += 1
    return occupied, len(xs) * len(ys)


def analyse_split(root: Path, tile: int, overlap: float,
                  limit: int | None = None) -> dict:
    from PIL import Image

    img_dir = root / "images"
    ann_dir = root / "annotations"
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit:
        paths = paths[:limit]

    sizes: list[float] = []
    per_image: list[int] = []
    cls_counter: Counter[int] = Counter()
    occupied_total = tiles_total = 0
    n_ignored = 0
    dims: Counter[tuple[int, int]] = Counter()

    for p in paths:
        with Image.open(p) as im:
            w, h = im.size
        dims[(w, h)] += 1

        ann = ann_dir / (p.stem + ".txt")
        boxes = []
        if ann.exists():
            for o in parse_visdrone_annotation(ann):
                if o.ignored:
                    n_ignored += 1
                    continue
                x1, y1, x2, y2 = o.box_xyxy
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0 or bh <= 0:
                    continue
                boxes.append((x1, y1, x2, y2))
                sizes.append(float(np.sqrt(bw * bh)))
                cls_counter[o.category] += 1
        arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        per_image.append(len(arr))
        occ, tot = empty_tile_fraction(arr, w, h, tile, overlap)
        occupied_total += occ
        tiles_total += tot

    s = np.asarray(sizes)
    bins = {}
    for name, lo, hi in SIZE_BINS:
        bins[name] = int(((s >= lo) & (s < hi)).sum()) if len(s) else 0

    return {
        "split_dir": str(root),
        "images": len(paths),
        "objects": int(len(s)),
        "ignored_regions": n_ignored,
        "objects_per_image": {
            "mean": float(np.mean(per_image)) if per_image else 0.0,
            "median": float(np.median(per_image)) if per_image else 0.0,
            "max": int(np.max(per_image)) if per_image else 0,
        },
        "object_size_px": {
            "mean": float(s.mean()) if len(s) else 0.0,
            "median": float(np.median(s)) if len(s) else 0.0,
            "p10": float(np.percentile(s, 10)) if len(s) else 0.0,
            "p90": float(np.percentile(s, 90)) if len(s) else 0.0,
        },
        "size_bins": bins,
        "size_bins_pct": {k: (100.0 * v / len(s) if len(s) else 0.0)
                          for k, v in bins.items()},
        "class_counts": {VISDRONE_CLASSES.get(k, str(k)): v
                         for k, v in sorted(cls_counter.items())},
        "image_dims": [{"w": w, "h": h, "n": n}
                       for (w, h), n in dims.most_common(5)],
        "uniform_grid": {
            "tile_px": tile,
            "overlap": overlap,
            "tiles_total": tiles_total,
            "tiles_with_objects": occupied_total,
            "empty_tile_fraction": (1.0 - occupied_total / tiles_total)
                                   if tiles_total else 0.0,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    choices=sorted(SPLIT_DIRS))
    ap.add_argument("--tile", type=int, default=512,
                    help="tile edge for the empty-tile statistic")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=None,
                    help="only analyse the first N images (quick look)")
    ap.add_argument("--no-convert", action="store_true",
                    help="statistics only, skip COCO conversion")
    args = ap.parse_args()

    report = {"tile_px": args.tile, "overlap": args.overlap, "splits": {}}

    for split in args.splits:
        root = args.data_dir / SPLIT_DIRS[split]
        if not root.is_dir():
            print(f"[skip] {split}: {root} not found "
                  f"-> run scripts/download_visdrone.py")
            continue

        if not args.no_convert:
            out_json = args.data_dir / "coco" / f"visdrone_{split}.json"
            print(f"[convert] {split} -> {out_json}")
            coco = visdrone_to_coco(root, out_json)
            print(f"           {len(coco['images'])} images, "
                  f"{len(coco['annotations'])} annotations")

        print(f"[analyse] {split}")
        stats = analyse_split(root, args.tile, args.overlap, args.limit)
        report["splits"][split] = stats

        sz = stats["object_size_px"]
        ug = stats["uniform_grid"]
        print(f"           objects            {stats['objects']}")
        print(f"           median size        {sz['median']:.1f} px "
              f"(p10 {sz['p10']:.1f}, p90 {sz['p90']:.1f})")
        pct = stats["size_bins_pct"]
        print(f"           under 16 px        "
              f"{pct['very_tiny'] + pct['tiny']:.1f}%")
        print(f"           objects/image      "
              f"{stats['objects_per_image']['mean']:.1f} mean, "
              f"{stats['objects_per_image']['max']} max")
        print(f"           EMPTY TILE FRACTION {ug['empty_tile_fraction']:.3f}"
              f"   ({ug['tiles_with_objects']}/{ug['tiles_total']} occupied)")

    if report["splits"]:
        out = B.write_manifest("dataset_stats_visdrone", report)
        print(f"\nwrote {out}")
        print("\nRead the empty-tile fraction as the ceiling on what DAT can")
        print("save: a uniform grid pays for every tile, DAT tries to pay only")
        print("for the occupied ones. Low fraction -> the premise does not hold")
        print("on this data and the method cannot help.")
    else:
        print("nothing analysed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
