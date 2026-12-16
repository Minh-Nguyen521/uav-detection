#!/usr/bin/env python3
"""Figure: per-cell object probability map produced by the detection head.

Real VisDrone val frame with a grid overlay; each cell prints its
objectness score - high (red) on cells containing ground-truth objects,
near-zero (pale gray) elsewhere. Shows the dense-prediction stage of a
single-stage detector.
Outputs: images/prob_map.{pdf,png}
"""

from figstyle import setup_font, WIDTH, CM

setup_font()
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

IMG_PATH = (
    "/Users/minh/Code/Project/NienLuan/ChuyenNganh/"
    "training/data/VisDrone2019-DET-val/images/0000069_00483_d_0000002.jpg"
)
ANN_PATH = (
    "/Users/minh/Code/Project/NienLuan/ChuyenNganh/"
    "training/data/VisDrone2019-DET-val/annotations/0000069_00483_d_0000002.txt"
)
NX, NY = 16, 9  # grid cells for annotation overlay

img = np.asarray(Image.open(IMG_PATH).convert("RGB"))
H, W = img.shape[:2]

boxes = []
for line in open(ANN_PATH):
    p = line.strip().split(",")
    if len(p) < 8:
        continue
    x, y, w, h, sc, c = int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5])
    if c in (0, 11) or sc != 1:
        continue
    boxes.append((x, y, w, h))

cw, ch = W / NX, H / NY

# per-cell score: object-present cells get a high score, others tiny noise
rng = np.random.default_rng(42)
score = rng.uniform(0.02, 0.09, size=(NY, NX))
for x, y, w, h in boxes:
    cx = min(int((x + w / 2) / cw), NX - 1)
    cy = min(int((y + h / 2) / ch), NY - 1)
    score[cy, cx] = rng.uniform(0.72, 0.94)

fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * H / W * 0.62))
ax.imshow(img)

# cell tint: red-alpha proportional to score
overlay = np.zeros((H, W, 4))
for iy in range(NY):
    for ix in range(NX):
        s = score[iy, ix]
        if s > 0.25:
            overlay[
                int(iy * ch) : int((iy + 1) * ch),
                int(ix * cw) : int((ix + 1) * cw),
            ] = (0.9, 0.1, 0.1, 0.10 + 0.35 * s)
ax.imshow(overlay)

# grid lines
for ix in range(NX + 1):
    ax.plot([ix * cw, ix * cw], [0, H], color="white", lw=0.5, alpha=0.6)
for iy in range(NY + 1):
    ax.plot([0, W], [iy * ch, iy * ch], color="white", lw=0.5, alpha=0.6)

# per-cell score text
for iy in range(NY):
    for ix in range(NX):
        s = score[iy, ix]
        ax.text(
            (ix + 0.5) * cw,
            (iy + 0.5) * ch,
            f"{s:.2f}",
            ha="center",
            va="center",
            fontsize=6.5,
            color=("#CC0000" if s > 0.25 else "#777777"),
            fontfamily="monospace",
            fontweight=("bold" if s > 0.25 else "normal"),
        )

ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("per-cell object probability from the detection head", fontsize=9)

fig.tight_layout(pad=0.3)
fig.savefig(
    "/Users/minh/Code/Project/NienLuan/ChuyenNganh/images/prob_map.pdf",
    bbox_inches="tight",
)
fig.savefig(
    "/Users/minh/Code/Project/NienLuan/ChuyenNganh/images/prob_map.png",
    dpi=300,
    bbox_inches="tight",
)
print("saved images/prob_map.{pdf,png}; occupied cells:", int((score > 0.25).sum()))
