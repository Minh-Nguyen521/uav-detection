#!/usr/bin/env python3
"""Figure: per-cell predictions decoded into final detections.

Same frame/grid as prob_map: cells above threshold keep their regressed
box (decoded from cell centre + offsets, drawn snapped to the objects);
cells below threshold show their raw prediction being discarded.
Outputs: images/predictions.{pdf,png}
"""

from figstyle import setup_font, WIDTH

setup_font()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image

BASE = "/Users/minh/Code/Project/NienLuan/ChuyenNganh"
IMG_PATH = (
    f"{BASE}/training/data/VisDrone2019-DET-val/images/0000069_00483_d_0000002.jpg"
)
ANN_PATH = (
    f"{BASE}/training/data/VisDrone2019-DET-val/annotations/0000069_00483_d_0000002.txt"
)
NX, NY = 16, 9

img = np.asarray(Image.open(IMG_PATH).convert("RGB"))
H, W = img.shape[:2]
cw, ch = W / NX, H / NY

objs = []
for line in open(ANN_PATH):
    p = line.strip().split(",")
    if len(p) < 8:
        continue
    x, y, w, h, sc, c = int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5])
    if c in (0, 11) or sc != 1:
        continue
    objs.append((x, y, w, h))

rng = np.random.default_rng(7)

fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * H / W * 0.62))
ax.imshow(img)

# grid, faint
for ix in range(NX + 1):
    ax.plot([ix * cw, ix * cw], [0, H], color="white", lw=0.4, alpha=0.35)
for iy in range(NY + 1):
    ax.plot([0, W], [iy * ch, iy * ch], color="white", lw=0.4, alpha=0.35)

kept, dropped = [], []

# predictions on occupied cells: regressed boxes (slight jitter), green kept
for x, y, w, h in objs:
    cx, cy = x + w / 2, y + h / 2
    conf = rng.uniform(0.72, 0.94)
    jitter = rng.uniform(-2.5, 2.5, 4)  # regression error
    px, py = x + jitter[0], y + jitter[1]
    pw, ph = w * (1 + jitter[2] / 40), h * (1 + jitter[3] / 40)
    kept.append((px, py, pw, ph, conf))
    # mark the owning grid cell
    gx, gy = min(int(cx / cw), NX - 1), min(int(cy / ch), NY - 1)
    ax.add_patch(
        Rectangle((gx * cw, gy * ch), cw, ch, fc=(0, 0.7, 0, 0.12), ec="none", zorder=2)
    )

# dropped: two low-conf spurious boxes on empty cells (discarded by threshold)
for sx, sy in [(4.7, 3.2), (11.2, 6.5)]:
    bx, by = sx * cw, sy * ch
    bw, bh = cw * 0.35, ch * 0.5
    dropped.append((bx, by, bw, bh))

for bx, by, bw, bh in dropped:
    ax.add_patch(
        Rectangle((bx, by), bw, bh, ec="#999999", fc="none", lw=0.8, ls=":", zorder=3)
    )

for px, py, pw, ph, conf in kept:
    ax.add_patch(Rectangle((px, py), pw, ph, ec="#00AA55", fc="none", lw=1.1, zorder=4))
    ax.text(
        px,
        py - 3,
        f"{conf:.2f}",
        fontsize=5.5,
        color="#00AA55",
        ha="left",
        va="bottom",
        fontfamily="monospace",
        zorder=5,
    )

leg = [
    Line2D(
        [0], [0], color="#00AA55", lw=1.4, label="kept prediction (decoded box + conf)"
    ),
    Line2D(
        [0], [0], color="#999999", lw=1.0, ls=":", label="below threshold, discarded"
    ),
    Rectangle(
        (0, 0),
        1,
        1,
        fc=(0, 0.7, 0, 0.25),
        ec="none",
        label="cell that owns the prediction",
    ),
]
ax.legend(
    handles=leg,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.10),
    ncol=3,
    fontsize=6.5,
    frameon=False,
    handlelength=1.5,
    columnspacing=1.0,
)

ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("predictions decoded per cell: box, class score, threshold", fontsize=9)

fig.savefig(f"{BASE}/images/predictions.pdf", bbox_inches="tight")
fig.savefig(f"{BASE}/images/predictions.png", dpi=300, bbox_inches="tight")
print(f"saved; kept={len(kept)} dropped={len(dropped)}")
