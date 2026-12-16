#!/usr/bin/env python3
"""P10: Gaussian splatting of object centres onto a density grid (Section 3.3.3).

Layout: colorbar attached via make_axes_locatable to panel (c) only,
so it never overlaps panel (c)'s title or neighbours.
"""

from figstyle import setup_font, WIDTH, CM

setup_font()
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image
from scipy.ndimage import gaussian_filter

CONFIG = {
    "IMAGE_PATH": "../training/data/VisDrone2019-DET-val/images/0000069_00483_d_0000002.jpg",
    "ANNOT_PATH": "../training/data/VisDrone2019-DET-val/annotations/0000069_00483_d_0000002.txt",
    "CELL": 32,
    "SIGMA_CELLS": 1.0,
    "OUT_PDF": "../images/gaussian_splat.pdf",
    "OUT_PNG": "../images/gaussian_splat.png",
}


def parse_ann(path):
    objs, ign = [], []
    for line in open(path):
        p = line.strip().split(",")
        if len(p) < 8:
            continue
        x, y, w, h = (int(v) for v in p[:4])
        sc, c = int(p[4]), int(p[5])
        if c == 0:
            ign.append((x, y, w, h))
        elif c == 11:
            continue
        elif sc == 1 and 1 <= c <= 10:
            objs.append((x, y, w, h))
    return objs, ign


img = np.asarray(Image.open(CONFIG["IMAGE_PATH"]).convert("RGB"))
H, W = img.shape[:2]
c = CONFIG["CELL"]
g_w, g_h = -(-W // c), -(-H // c)
objs, ign = parse_ann(CONFIG["ANNOT_PATH"])
centres = [(x + w / 2, y + h / 2) for (x, y, w, h) in objs]
N = len(centres)

grid = np.zeros((g_h, g_w))
for cx, cy in centres:
    gx = int(cx / W * g_w)
    gy = int(cy / H * g_h)
    gx = min(gx, g_w - 1)
    gy = min(gy, g_h - 1)
    grid[gy, gx] += 1
smoothed = gaussian_filter(grid, sigma=CONFIG["SIGMA_CELLS"])
smoothed *= N / smoothed.sum()
assert abs(smoothed.sum() - N) < 1e-6
print("grid", g_w, "x", g_h, "objects N =", N)
print("grid sum after rescale:", smoothed.sum())

fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 5.6 * CM))

# --- (a) annotated frame ---
ax = axes[0]
ax.imshow(img)
for x, y, w, h in objs:
    ax.add_patch(Rectangle((x, y), w, h, ec="black", fc="none", lw=0.5))
    ax.plot(x + w / 2, y + h / 2, "+", color="black", ms=3)
ax.set_title("(a) annotated frame", fontsize=9, pad=6)
ax.set_xticks([])
ax.set_yticks([])
legend_a = [
    Rectangle((0, 0), 1, 1, ec="black", fc="none", lw=0.8, label="ground-truth box"),
    Line2D([0], [0], marker="+", color="black", ls="none", ms=4, label="object centre"),
]
ax.legend(
    handles=legend_a,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.03),
    fontsize=7.5,
    frameon=False,
    handlelength=1.4,
    ncol=2,
    handletextpad=0.5,
    columnspacing=1.2,
)

# --- (b) point masses ---
ax = axes[1]
ax.imshow(grid, cmap="gray_r", origin="upper", vmin=0, vmax=max(grid.max(), 1))
ax.set_title(f"(b) point masses ({int(grid.sum())})", fontsize=9, pad=6)
ax.set_xticks([])
ax.set_yticks([])

# --- (c) Gaussian-smoothed density ---
ax = axes[2]
vmax = max(smoothed.max(), 1e-6)
im_c = ax.imshow(smoothed, cmap="gray_r", origin="upper", vmin=0, vmax=vmax)
ax.set_title("(c) Gaussian $\\sigma$ = 1 cell", fontsize=9, pad=6)
ax.set_xticks([])
ax.set_yticks([])

# --- dedicated colorbar beside panel (c) only, no overlap ---
ticks = np.linspace(0, vmax, 4)
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.1)
cbar = fig.colorbar(im_c, cax=cax, ticks=ticks)
cbar.set_label("objects per cell", rotation=90, labelpad=8, fontsize=8)
cbar.ax.tick_params(labelsize=8)

# --- consistent spines ---
for a in axes:
    for s in a.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(1.0)

fig.savefig(CONFIG["OUT_PDF"], bbox_inches="tight")
fig.savefig(CONFIG["OUT_PNG"], dpi=300, bbox_inches="tight")
print("outputs:", CONFIG["OUT_PDF"], CONFIG["OUT_PNG"])
