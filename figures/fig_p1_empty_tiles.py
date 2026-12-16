#!/usr/bin/env python3
"""P1: Empty tiles on a real VisDrone frame (Section 1.4)."""
import os, glob, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

CONFIG = {
    "IMAGE_PATH": None,          # None -> AUTO_PICK
    "ANNOT_PATH": None,
    "VAL_DIR": "../training/data/VisDrone2019-DET-val",
    "TILE": 256,
    "OVERLAP": 0.2,
    "OCCUPANCY_RULE": "centre",   # centre | any_overlap
    "TARGET_EMPTY_FRAC": 0.372,
    "MIN_OBJECTS": 20,
    "OUT_PDF": "../images/empty_tiles_frame.pdf",
    "OUT_PNG": "../images/empty_tiles_frame.png",
    "SEED": 42,
}
rng = np.random.default_rng(CONFIG["SEED"])

def tile_starts(extent, t, stride):
    starts = list(range(0, extent - t + 1, stride)) if extent > t else [0]
    if not starts:
        starts = [0]
    # snap final tile flush to edge
    if starts[-1] + t < extent:
        starts.append(extent - t)
    else:
        starts[-1] = extent - t if starts[-1] + t == extent and starts[-1] != 0 else starts[-1]
    # dedupe, keep sorted
    starts = sorted(set(starts))
    return starts

def parse_ann(path):
    objs, ign = [], []
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 8:
                continue
            x, y, w, h = (int(v) for v in p[:4])
            score, cat = int(p[4]), int(p[5])
            if cat == 0:            # ignored region
                ign.append((x, y, w, h))
            elif cat == 11:         # others: skip
                continue
            elif score == 1 and 1 <= cat <= 10:
                objs.append((x, y, w, h))
    return objs, ign

def occupancy(objs, ign, sx, sy, t, W, H, rule="centre"):
    """Occupied = at least one object centre inside the tile and not inside an
    ignored region (this reproduces the 37.2% pilot measurement)."""
    mask = np.zeros((len(sy), len(sx)), dtype=bool)
    for j, y0 in enumerate(sy):
        for i, x0 in enumerate(sx):
            x1, y1 = min(x0 + t, W), min(y0 + t, H)
            for (ox, oy, ow, oh) in objs:
                cx, cy = ox + ow / 2.0, oy + oh / 2.0
                in_ign = any(ix <= cx < ix + iw and iy <= cy < iy + ih
                             for (ix, iy, iw, ih) in ign)
                if in_ign:
                    continue
                if rule == "centre":
                    if x0 <= cx < x1 and y0 <= cy < y1:
                        mask[j, i] = True; break
                else:
                    if ox < x1 and ox + ow > x0 and oy < y1 and oy + oh > y0:
                        mask[j, i] = True; break
    return mask

img_files = sorted(glob.glob(os.path.join(CONFIG["VAL_DIR"], "images", "*.jpg")))
assert img_files, "no val images found"

if CONFIG["IMAGE_PATH"]:
    best = (CONFIG["IMAGE_PATH"], CONFIG["ANNOT_PATH"])
else:
    best = None
    # AUTO_PICK: image whose empty fraction is closest to 37% among >= 20 objects
    stats = []
    for ip in img_files:
        ap = os.path.join(CONFIG["VAL_DIR"], "annotations",
                          os.path.splitext(os.path.basename(ip))[0] + ".txt")
        if not os.path.exists(ap):
            continue
        with Image.open(ip) as im:
            W, H = im.size
        t, o = CONFIG["TILE"], CONFIG["OVERLAP"]
        stride = round(t * (1 - o))
        sx = tile_starts(W, t, stride); sy = tile_starts(H, t, stride)
        objs, ign = parse_ann(ap)
        if len(objs) < CONFIG["MIN_OBJECTS"]:
            continue
        m = occupancy(objs, ign, sx, sy, t, W, H, CONFIG["OCCUPANCY_RULE"])
        stats.append((abs((~m).mean() - CONFIG["TARGET_EMPTY_FRAC"]), ip, ap))
    stats.sort(key=lambda s: s[0])
    _, ip, ap = stats[0]

img = np.asarray(Image.open(ip).convert("RGB"))
H, W = img.shape[:2]
t, o = CONFIG["TILE"], CONFIG["OVERLAP"]
stride = round(t * (1 - o))
sx = tile_starts(W, t, stride); sy = tile_starts(H, t, stride)
objs, ign = parse_ann(ap)
mask = occupancy(objs, ign, sx, sy, t, W, H, CONFIG["OCCUPANCY_RULE"])
n_tiles = mask.size
n_empty = int((~mask).sum())
E = n_empty / n_tiles

fig, ax = plt.subplots(figsize=(15 / 2.54, 15 / 2.54 * H / W))
ax.imshow(img)
for j, y0 in enumerate(sy):
    for i, x0 in enumerate(sx):
        w = min(t, W - x0); h = min(t, H - y0)
        if mask[j, i]:
            # occupied tile: bright green outline
            ax.add_patch(Rectangle((x0, y0), w, h, linewidth=1.1,
                                   edgecolor="#00e676", facecolor="none",
                                   zorder=3))
        else:
            # empty tile: semi-transparent orange fill + white hatching
            ax.add_patch(Rectangle((x0, y0), w, h, linewidth=1.1,
                                   edgecolor="#ff5252", facecolor="#ff7043",
                                   alpha=0.35, zorder=3))
            ax.add_patch(Rectangle((x0, y0), w, h, linewidth=0.0,
                                   facecolor="none", edgecolor="white",
                                   hatch="////", zorder=3.5))
for (ox, oy, ow, oh) in objs:
    ax.add_patch(Rectangle((ox, oy), ow, oh, linewidth=1.4,
                           edgecolor="#ffe600", facecolor="none", zorder=4))
    ax.plot(ox + ow / 2, oy + oh / 2, marker="o", ms=2.6,
            mfc="#ff1744", mec="white", mew=0.4, zorder=5)
for (ox, oy, ow, oh) in ign:
    ax.add_patch(Rectangle((ox, oy), ow, oh, linewidth=1.0,
                           edgecolor="white", facecolor="none",
                           linestyle=":", zorder=4))
ax.text(0.012, 0.018, f"{n_tiles} tiles, {n_empty} empty ({E*100:.1f}%)",
        transform=ax.transAxes, fontsize=13, color="black",
        bbox=dict(facecolor="white", edgecolor="black", pad=4), zorder=6)
ax.set_xlabel("x (px)", fontsize=13)
ax.set_ylabel("y (px)", fontsize=13)
ax.tick_params(labelsize=11)
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(pad=0.3)
os.makedirs(os.path.dirname(CONFIG["OUT_PDF"]), exist_ok=True)
fig.savefig(CONFIG["OUT_PDF"]); fig.savefig(CONFIG["OUT_PNG"], dpi=300)
print("file:", os.path.basename(ip))
print("image WxH:", W, H, "objects:", len(objs), "ignored:", len(ign))
print(f"starts x: {sx}")
print(f"starts y: {sy}")
print("n_tiles:", n_tiles, "empty:", n_empty, f"E = {E*100:.1f}%")
print("outputs:", CONFIG["OUT_PDF"], CONFIG["OUT_PNG"])
