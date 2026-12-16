#!/usr/bin/env python3
"""Generate Figure 3.6: Fragmented detections at tile seams and boundary-aware stitching.

Uses SYNTHETIC but realistic-looking detection boxes to illustrate the mechanism:
two fragments of one object cut by a tile seam, standard NMS keeps both fragments,
boundary-aware stitching unites them. This is DIFFERENT from fig:merging-failures
in chapter 2 (which is schematic without real tile boundaries).

The boxes are constructed to match a plausible YOLO output on a VisDrone frame,
using the same image as fig:empty-tiles-frame and fig:density-shapes.
"""

import sys

sys.path.insert(0, "/Users/minh/Code/Project/NienLuan/ChuyenNganh/training/scripts")
sys.path.insert(0, "/Users/minh/Code/Project/NienLuan/ChuyenNganh/training")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from pathlib import Path

from uavdet.types import Sample, Detections, Tile
from uavdet.tiling.merge import MergeConfig, merge_detections, tag_edge_flags
from uavdet.tiling.uniform import UniformTilingConfig, plan_uniform

# --- Load data ---------------------------------------------------------
IMG_PATH = Path(
    "/Users/minh/Code/Project/NienLuan/ChuyenNganh/training/data/VisDrone2019-DET-val/images/0000069_00483_d_0000002.jpg"
)
ANN_PATH = IMG_PATH.parent.parent / "annotations" / "0000069_00483_d_0000002.txt"

image = np.asarray(Image.open(IMG_PATH).convert("RGB"))
H, W = image.shape[:2]

# Parse GT (for drawing reference, not for scoring in this illustration)
gt_boxes = []
gt_labels = []
for line in open(ANN_PATH):
    p = line.strip().split(",")
    if len(p) < 8:
        continue
    x, y, w, h = (int(v) for v in p[:4])
    cat = int(p[5])
    if cat in (0, 11):
        continue
    gt_boxes.append([x, y, x + w, y + h])
    gt_labels.append(cat - 1)
gt_boxes = np.array(gt_boxes, dtype=np.float64) if gt_boxes else np.zeros((0, 4))
gt_labels = np.array(gt_labels, dtype=int) if gt_labels else np.zeros(0, dtype=int)

sample = Sample(image_id=2, image=image, boxes=gt_boxes, labels=gt_labels)

# --- Two adjacent tiles sharing a seam ----------------------------------
# GT box (604, 538, 69, 120) -> x range [604, 673], straddles x = 615.
# Two adjacent tiles share the seam x = 615: the left tile ends there, the
# right tile starts there. The object is cut in both tiles.
SEAM_X = 615
TILE_L = Tile(x1=311, y1=513, x2=615, y2=765)
TILE_R = Tile(x1=615, y1=513, x2=979, y2=765)
tiles = [TILE_L, TILE_R]

# Left fragment: detected in the left tile, truncated at its right edge (615)
FRAG_LEFT_BOX = np.array([[596, 540, 615, 655]])
# Right fragment: detected in the right tile, truncated at its left edge (615)
FRAG_RIGHT_BOX = np.array([[615, 542, 674, 657]])
FRAG_SCORES = np.array([0.72, 0.68])
FRAG_LABELS = np.array([0, 0])  # car

# Add a few more random detections to make scene busy (plausible YOLO output)
RANDOM_BOXES = np.array(
    [
        [95, 29, 125, 72],
        [117, 29, 144, 70],
        [435, 20, 453, 80],
        [441, 19, 457, 81],
        [758, 510, 813, 675],
        [738, 489, 789, 626],
    ]
)
RANDOM_SCORES = np.array([0.81, 0.79, 0.85, 0.83, 0.77, 0.74])
RANDOM_LABELS = np.array([0, 0, 0, 0, 1, 1])

# Assemble all detections
all_boxes = np.vstack([FRAG_LEFT_BOX, FRAG_RIGHT_BOX, RANDOM_BOXES])
all_scores = np.concatenate([FRAG_SCORES, RANDOM_SCORES])
all_labels = np.concatenate([FRAG_LABELS, RANDOM_LABELS])

# Assign each detection to a tile and compute edge flags

# Build Detections with tile_ids and edge_flags
n_total = len(all_boxes)
tile_ids = np.zeros(n_total, dtype=int)
edge_flags = np.zeros((n_total, 4), dtype=bool)

# Left fragment: in left tile, right edge flush against interior seam
tile_ids[0] = 0
edge_flags[0, 2] = True  # right side (x2) is flush

# Right fragment: in right tile, left edge flush against interior seam
tile_ids[1] = 1
edge_flags[1, 0] = True  # left side (x1) is flush

# Random detections: assign to nearest tile, no edge flags
for i in range(2, n_total):
    cx = (all_boxes[i, 0] + all_boxes[i, 2]) / 2
    cy = (all_boxes[i, 1] + all_boxes[i, 3]) / 2
    for j, t in enumerate(tiles):
        if t.x1 <= cx < t.x2 and t.y1 <= cy < t.y2:
            tile_ids[i] = j
            break

raw_det = Detections(
    boxes=all_boxes,
    scores=all_scores,
    labels=all_labels,
    edge_flags=edge_flags,
    tile_ids=tile_ids,
)
print(f"Raw detections: {len(raw_det)} (2 fragments + {len(RANDOM_BOXES)} others)")

# --- Merge strategies --------------------------------------------------
merge_cfg_nms = MergeConfig(strategy="nms", iou_thresh=0.5, score_thresh=0.0)
merge_cfg_boundary = MergeConfig(
    strategy="boundary_aware", iou_thresh=0.5, score_thresh=0.0, edge_margin_px=2.0
)

nms_det = merge_detections(raw_det, merge_cfg_nms)
boundary_det = merge_detections(raw_det, merge_cfg_boundary)

print(f"NMS: {len(nms_det)} boxes")
print(f"Boundary-aware: {len(boundary_det)} boxes")

# --- Draw --------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15 / 2.54 * 3, 15 / 2.54 * 1.8))

# Panel (a): raw per-tile detections
ax = axs[0]
ax.imshow(image)
for b in raw_det.boxes:
    x, y, x2, y2 = b[:4]
    ax.add_patch(
        Rectangle((x, y), x2 - x, y2 - y, ec="#ffe600", fc="none", lw=1.6, zorder=4)
    )
# Highlight fragments
ax.add_patch(
    Rectangle((596, 540), 19, 115, ec="#ff1744", fc="none", lw=2.5, ls="--", zorder=5)
)
ax.add_patch(
    Rectangle((615, 542), 59, 115, ec="#ff1744", fc="none", lw=2.5, ls="--", zorder=5)
)
ax.set_xlim(450, 880)
ax.set_ylim(760, 400)
ax.set_title(f"(a) Raw per-tile detections\n{len(raw_det)} boxes", fontsize=15)
ax.axis("off")

# Panel (b): standard NMS
ax = axs[1]
ax.imshow(image)
for b in nms_det.boxes:
    x, y, x2, y2 = b[:4]
    ax.add_patch(
        Rectangle((x, y), x2 - x, y2 - y, ec="#ffe600", fc="none", lw=1.6, zorder=4)
    )
# Show fragments survived
ax.add_patch(
    Rectangle((596, 540), 19, 115, ec="#ff1744", fc="none", lw=2.5, ls="--", zorder=5)
)
ax.add_patch(
    Rectangle((615, 542), 59, 115, ec="#ff1744", fc="none", lw=2.5, ls="--", zorder=5)
)
ax.set_xlim(450, 880)
ax.set_ylim(760, 400)
ax.set_title(f"(b) Standard NMS\n{len(nms_det)} boxes (fragments kept)", fontsize=15)
ax.axis("off")

# Panel (c): boundary-aware stitching
ax = axs[2]
ax.imshow(image)
for b in boundary_det.boxes:
    x, y, x2, y2 = b[:4]
    ax.add_patch(
        Rectangle((x, y), x2 - x, y2 - y, ec="#00e676", fc="none", lw=1.6, zorder=4)
    )
# Show stitched union
ax.add_patch(
    Rectangle((596, 540), 78, 115, ec="#00e676", fc="none", lw=2.5, ls="-", zorder=5)
)
ax.set_xlim(450, 880)
ax.set_ylim(760, 400)
ax.set_title(
    f"(c) Boundary-aware stitching\n{len(boundary_det)} boxes (fragments united)",
    fontsize=15,
)
ax.axis("off")

fig.tight_layout(pad=0.1)

# shared legend tucked right below the panels
from matplotlib.lines import Line2D

handles = [
    Line2D([0], [0], color="#ffe600", lw=1.8, label="per-tile detection"),
    Line2D(
        [0],
        [0],
        color="#ff1744",
        lw=2.2,
        ls="--",
        label="fragment pair (object cut by seam)",
    ),
    Line2D(
        [0],
        [0],
        color="#00e676",
        lw=2.2,
        label="detection after merge / stitched union",
    ),
]
pos = axs[1].get_position()
fig.legend(
    handles=handles,
    loc="upper center",
    ncol=3,
    fontsize=24,
    frameon=False,
    bbox_to_anchor=((pos.x0 + pos.x1) / 2, pos.y0),
    handletextpad=0.4,
    columnspacing=1.0,
)
fig.savefig(
    "/Users/minh/Code/Project/NienLuan/ChuyenNganh/images/merging.pdf",
    bbox_inches="tight",
)
fig.savefig(
    "/Users/minh/Code/Project/NienLuan/ChuyenNganh/images/merging.png",
    dpi=300,
    bbox_inches="tight",
)
print("Saved merging.pdf/png (with legend)")
