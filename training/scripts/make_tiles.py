#!/usr/bin/env python3
"""Pre-generate a tiled, YOLO-format copy of VisDrone-DET on disk."""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import Counter
from pathlib import Path

import numpy as np

import _bootstrap as B

B.require("PIL", "pip install pillow")

from PIL import Image  # noqa: E402

# VisDrone-DET categories, ids 1..10 (0 and 11 are ignore / "others").
VISDRONE_CLASSES = {
    1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor",
}
VISDRONE_IGNORE_CATEGORIES = {0, 11}

SPLIT_DIRS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test-dev": "VisDrone2019-DET-test-dev",
}
IMG_EXT = {".jpg", ".jpeg", ".png"}

# VisDrone ids are 1..10; YOLO wants 0..9 in this exact order.
YOLO_NAMES = [VISDRONE_CLASSES[i] for i in sorted(VISDRONE_CLASSES)]
NC = len(YOLO_NAMES)


def parse_visdrone_line(line: str):
    """Parse one VisDrone annotation line -> (box, category, ignored) or None."""
    line = line.strip().rstrip(",")
    if not line:
        return None
    parts = [p for p in line.split(",") if p != ""]
    if len(parts) < 6:
        return None
    try:
        x, y, w, h = (float(parts[0]), float(parts[1]),
                      float(parts[2]), float(parts[3]))
        score = int(float(parts[4]))
        cat = int(float(parts[5]))
    except ValueError:
        return None
    ignored = (score == 0) or (cat in VISDRONE_IGNORE_CATEGORIES)
    return x, y, x + w, y + h, cat, ignored


# Grid -- must stay identical to prepare_data.empty_tile_fraction
def tile_origins(w: int, h: int, tile: int,
                 overlap: float) -> tuple[list[int], list[int]]:
    """Top-left corners of the uniform grid (flush-edge tile appended)."""
    step = max(1, int(round(tile * (1.0 - overlap))))
    xs = list(range(0, max(1, w - tile + 1), step))
    ys = list(range(0, max(1, h - tile + 1), step))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    return xs, ys


def image_rng(seed: int, stem: str) -> np.random.Generator:
    """Per-image RNG: empty-tile draws must not depend on run order."""
    h = int.from_bytes(
        hashlib.blake2b(stem.encode("utf-8"), digest_size=8).digest(), "big")
    return np.random.default_rng([seed, h])


# Annotations
def load_objects(ann_path: Path, w: int, h: int):
    """-> (boxes xyxy float, labels 0..9 int, ignore-regions xyxy float), clipped to image."""
    boxes, labels, ignores = [], [], []
    if ann_path.exists():
        with open(ann_path, "r", encoding="utf-8-sig") as fh:
            for line in fh:
                parsed = parse_visdrone_line(line)
                if parsed is None:
                    continue
                x1, y1, x2, y2, cat, ignored = parsed
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(w), x2), min(float(h), y2)
                if x2 - x1 <= 1 or y2 - y1 <= 1:
                    continue
                if ignored:
                    ignores.append((x1, y1, x2, y2))
                elif 1 <= cat <= NC:
                    boxes.append((x1, y1, x2, y2))
                    labels.append(cat - 1)  # 1..10 -> 0..9
    return (np.asarray(boxes, np.float64).reshape(-1, 4),
            np.asarray(labels, np.int64).reshape(-1),
            np.asarray(ignores, np.float64).reshape(-1, 4))


def crop_tile(arr: np.ndarray, x: int, y: int, tile: int) -> np.ndarray:
    """Tile-sized crop, zero-padded when the source image is under one tile."""
    h, w = arr.shape[:2]
    sub = arr[y:min(h, y + tile), x:min(w, x + tile)]
    if sub.shape[0] != tile or sub.shape[1] != tile:
        out = np.zeros((tile, tile, arr.shape[2]), arr.dtype)
        out[:sub.shape[0], :sub.shape[1]] = sub
        sub = out
    return sub


# One split
def tile_split(root: Path, out: Path, split: str, args) -> dict:
    img_out = out / "images" / split
    lbl_out = out / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    paths = sorted(p for p in (root / "images").iterdir()
                   if p.suffix.lower() in IMG_EXT)
    if args.limit:
        paths = paths[:args.limit]

    st: Counter = Counter()
    cls_counts: Counter = Counter()
    t0 = time.perf_counter()

    for n, p in enumerate(paths, 1):
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"))
        h, w = arr.shape[:2]

        boxes, labels, ignores = load_objects(
            root / "annotations" / (p.stem + ".txt"), w, h)
        st["images"] += 1
        st["objects_in"] += len(boxes)
        st["ignore_regions_in"] += len(ignores)

        if len(ignores) and args.ignore_mode == "mask":
            arr = arr.copy()
            for (ix1, iy1, ix2, iy2) in ignores:
                arr[int(np.floor(iy1)):int(np.ceil(iy2)),
                    int(np.floor(ix1)):int(np.ceil(ix2))] = 0
            st["ignore_regions_masked"] += len(ignores)

        rng = image_rng(args.seed, p.stem)
        xs, ys = tile_origins(w, h, args.tile, args.overlap)
        st["tiles_in_grid"] += len(xs) * len(ys)
        # Objects that survive in NO tile at all bound recall.
        kept_anywhere = np.zeros(len(boxes), bool)

        for y in ys:
            for x in xs:
                tx2, ty2 = x + args.tile, y + args.tile

                if args.ignore_mode == "drop-tile" and len(ignores):
                    ov = ((np.minimum(ignores[:, 2], tx2)
                           - np.maximum(ignores[:, 0], x)).clip(0)
                          * (np.minimum(ignores[:, 3], ty2)
                             - np.maximum(ignores[:, 1], y)).clip(0))
                    if (ov > 0).any():
                        st["tiles_dropped_ignore"] += 1
                        continue

                if len(boxes):
                    ix1 = np.maximum(boxes[:, 0], x)
                    iy1 = np.maximum(boxes[:, 1], y)
                    ix2 = np.minimum(boxes[:, 2], tx2)
                    iy2 = np.minimum(boxes[:, 3], ty2)
                    iw = (ix2 - ix1).clip(0)
                    ih = (iy2 - iy1).clip(0)
                    inter = iw * ih
                    area = ((boxes[:, 2] - boxes[:, 0])
                            * (boxes[:, 3] - boxes[:, 1]))
                    ratio = inter / np.maximum(area, 1e-9)
                    keep = (ratio >= args.min_visible) & (iw > 1) & (ih > 1)
                    st["boxes_dropped_boundary"] += int(((inter > 0) & ~keep).sum())
                    kept_anywhere |= keep
                else:
                    keep = np.zeros(0, bool)

                n_keep = int(keep.sum())
                if n_keep == 0:
                    if rng.random() >= args.empty_keep_prob:
                        st["tiles_skipped_empty"] += 1
                        continue
                    st["tiles_empty_kept"] += 1

                stem = f"{p.stem}_x{x}_y{y}"
                ip = img_out / f"{stem}.jpg"
                lp = lbl_out / f"{stem}.txt"
                if ip.exists() and lp.exists() and not args.overwrite:
                    st["tiles_reused"] += 1
                    st["tiles_written"] += 1
                    st["boxes_out"] += n_keep
                    continue

                lines = []
                if n_keep:
                    kx1, ky1 = ix1[keep] - x, iy1[keep] - y
                    kx2, ky2 = ix2[keep] - x, iy2[keep] - y
                    cx = ((kx1 + kx2) / 2.0 / args.tile).clip(0.0, 1.0)
                    cy = ((ky1 + ky2) / 2.0 / args.tile).clip(0.0, 1.0)
                    bw = ((kx2 - kx1) / args.tile).clip(0.0, 1.0)
                    bh = ((ky2 - ky1) / args.tile).clip(0.0, 1.0)
                    for c, a, b, ww, hh in zip(labels[keep], cx, cy, bw, bh):
                        lines.append(
                            f"{int(c)} {a:.6f} {b:.6f} {ww:.6f} {hh:.6f}")
                        cls_counts[int(c)] += 1

                tile_arr = crop_tile(arr, x, y, args.tile)
                if n_keep == 0 and args.ignore_mode == "mask":
                    if float((tile_arr.sum(2) == 0).mean()) >= 0.5:
                        st["tiles_mostly_masked"] += 1
                Image.fromarray(tile_arr).save(ip, quality=args.jpeg_quality)
                lp.write_text("\n".join(lines) + ("\n" if lines else ""),
                              encoding="utf-8")
                st["tiles_written"] += 1
                st["boxes_out"] += n_keep

        st["objects_never_kept"] += int((~kept_anywhere).sum())

        if n % 250 == 0 or n == len(paths):
            el = time.perf_counter() - t0
            print(f"  [{split}] {n}/{len(paths)} images  "
                  f"{st['tiles_written']} tiles  "
                  f"{el:.0f}s  ({n / max(el, 1e-9):.1f} img/s)")

    stats = dict(st)
    for k in ("images", "objects_in", "ignore_regions_in",
              "ignore_regions_masked", "tiles_in_grid", "tiles_written",
              "tiles_empty_kept", "tiles_skipped_empty", "tiles_dropped_ignore",
              "tiles_reused", "boxes_out", "boxes_dropped_boundary",
              "objects_never_kept", "tiles_mostly_masked"):
        stats.setdefault(k, 0)
    stats["object_loss_fraction"] = (stats["objects_never_kept"]
                                     / stats["objects_in"]
                                     if stats["objects_in"] else 0.0)
    stats["seconds"] = time.perf_counter() - t0
    stats["tiles_per_image"] = (stats["tiles_in_grid"] / stats["images"]
                                if stats["images"] else 0.0)
    stats["empty_grid_fraction"] = (
        (stats["tiles_skipped_empty"] + stats["tiles_empty_kept"])
        / stats["tiles_in_grid"] if stats["tiles_in_grid"] else 0.0)
    stats["class_counts"] = {YOLO_NAMES[c]: v
                             for c, v in sorted(cls_counts.items())}
    return stats


# data.yaml, written by hand so pyyaml is not a tiling-time dependency
def write_data_yaml(out: Path, splits: list[str]) -> Path:
    have = {s: (out / "images" / s).is_dir() for s in splits}
    train_s = "train" if have.get("train") else splits[0]
    val_s = "val" if have.get("val") else train_s
    lines = [
        "# Written by scripts/make_tiles.py -- do not hand-edit except 'path'.",
        "# 'path' is absolute: if you move or re-mount this directory, fix it.",
        f"path: {out.resolve()}",
        f"train: images/{train_s}",
        f"val: images/{val_s}",
        "",
        f"nc: {NC}",
        "names:",
    ]
    lines += [f"  {i}: {n}" for i, n in enumerate(YOLO_NAMES)]
    p = out / "data.yaml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    choices=sorted(SPLIT_DIRS))
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--empty-keep-prob", type=float, default=0.1)
    ap.add_argument("--min-visible", type=float, default=0.35,
                    help="keep a clipped box only if this fraction of its "
                         "in-image area survives the crop")
    ap.add_argument("--ignore-mode", default="mask",
                    choices=["mask", "drop-tile", "keep"])
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <data-dir>/tiles_<tile>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N images per split (quick test)")
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--overwrite", action="store_true",
                    help="rewrite tiles that already exist on disk")
    args = ap.parse_args()

    if not 0.0 <= args.empty_keep_prob <= 1.0:
        raise SystemExit("--empty-keep-prob must be in [0, 1]")
    if not 0.0 < args.min_visible <= 1.0:
        raise SystemExit("--min-visible must be in (0, 1]")
    if not 0.0 <= args.overlap < 1.0:
        raise SystemExit("--overlap must be in [0, 1)")
    if args.tile < 32:
        raise SystemExit("--tile must be at least 32")

    out = Path(args.out or (args.data_dir / f"tiles_{args.tile}"))
    out.mkdir(parents=True, exist_ok=True)

    print(f"tiling -> {out}")
    print(f"  tile {args.tile}px  overlap {args.overlap}  "
          f"empty-keep {args.empty_keep_prob}  min-visible {args.min_visible}  "
          f"ignore-mode {args.ignore_mode}  seed {args.seed}")

    t0 = time.perf_counter()
    per_split: dict[str, dict] = {}
    for split in args.splits:
        root = args.data_dir / SPLIT_DIRS[split]
        if not root.is_dir():
            print(f"[skip] {split}: {root} not found "
                  f"-> run scripts/download_visdrone.py")
            continue
        print(f"[{split}] {root}")
        per_split[split] = tile_split(root, out, split, args)

    if not per_split:
        print("nothing tiled")
        return 1

    yaml_path = write_data_yaml(out, list(per_split))

    total = time.perf_counter() - t0
    manifest = {
        "script": "make_tiles.py",
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
        "out": str(out.resolve()),
        "data_yaml": str(yaml_path),
        "classes": {i: n for i, n in enumerate(YOLO_NAMES)},
        "splits": per_split,
        "total_seconds": total,
    }
    mp = B.write_manifest(f"make_tiles_tile{args.tile}_ov{args.overlap}",
                          manifest)

    # ---- summary table -----------------------------------------------------
    hdr = (f"{'split':<9}{'images':>8}{'grid':>10}{'t/img':>8}{'written':>10}"
           f"{'empty kept':>12}{'reused':>9}{'boxes':>10}{'dropped':>9}"
           f"{'ign.mask':>10}{'sec':>8}")
    print()
    print(hdr)
    print("-" * len(hdr))
    for s, v in per_split.items():
        print(f"{s:<9}{v['images']:>8}{v['tiles_in_grid']:>10}"
              f"{v['tiles_per_image']:>8.1f}{v['tiles_written']:>10}"
              f"{v['tiles_empty_kept']:>12}{v['tiles_reused']:>9}"
              f"{v['boxes_out']:>10}{v['boxes_dropped_boundary']:>9}"
              f"{v['ignore_regions_masked']:>10}{v['seconds']:>8.0f}")
    print()
    for s, v in per_split.items():
        seen = v["boxes_out"] + v["boxes_dropped_boundary"]
        drop_pct = 100.0 * v["boxes_dropped_boundary"] / max(1, seen)
        print(f"{s}: {v['empty_grid_fraction'] * 100:.1f}% of grid tiles empty "
              f"(cross-check against prepare_data.py)")
        print(f"     {drop_pct:.2f}% of tile-level box appearances dropped as "
              f"slivers (<{args.min_visible:.0%} visible), but only "
              f"{v['objects_never_kept']} of {v['objects_in']} source objects "
              f"({v['object_loss_fraction'] * 100:.2f}%) survive in NO tile "
              f"-- that is the recall ceiling this tiling imposes")
        print(f"     {v['ignore_regions_in']} ignore regions "
              f"({args.ignore_mode}); {v['tiles_mostly_masked']} written "
              f"background tiles are >=50% painted out")
    print()
    print(f"data.yaml  {yaml_path}")
    print(f"manifest   {mp}")
    print(f"total      {total:.0f}s")
    print()
    print(f"next: python3 train_yolo.py --data {yaml_path} --smoke")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
