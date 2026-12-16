#!/usr/bin/env python3
"""P11: Density -> threshold -> dilation -> selected tiles (Section 3.4)."""
from figstyle import setup_font, WIDTH, CM
setup_font()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from scipy.ndimage import gaussian_filter, binary_dilation

CONFIG = {
    "IMAGE_PATH": "../training/data/VisDrone2019-DET-val/images/0000069_00483_d_0000002.jpg",
    "ANNOT_PATH": "../training/data/VisDrone2019-DET-val/annotations/0000069_00483_d_0000002.txt",
    "CELL": 32, "SIGMA_CELLS": 1.0,
    "TILE": 256, "OVERLAP": 0.2, "TAU": 1.0, "DILATE_CELLS": 2,
    "SEED": 42,
}

def parse_ann(path):
    objs, ign = [], []
    for line in open(path):
        p = line.strip().split(",")
        if len(p) < 8: continue
        x, y, w, h = (int(v) for v in p[:4])
        sc, c = int(p[4]), int(p[5])
        if c == 0: ign.append((x, y, w, h))
        elif c == 11: continue
        elif sc == 1 and 1 <= c <= 10: objs.append((x, y, w, h))
    return objs, ign

def starts(extent, t, s):
    xs = list(range(0, extent - t + 1, s))
    if xs[-1] + t < extent: xs.append(extent - t)
    return sorted(set(xs))

img = plt.imread(CONFIG["IMAGE_PATH"])
if img.ndim == 3 and img.max() > 1.5: img = img / 255.0
H, W = img.shape[:2]
c = CONFIG["CELL"]; g_w, g_h = -(-W // c), -(-H // c)
objs, ign = parse_ann(CONFIG["ANNOT_PATH"])
N = len(objs)
grid = np.zeros((g_h, g_w))
for (x, y, w, h) in objs:
    grid[min(int((y + h/2) / H * g_h), g_h - 1),
         min(int((x + w/2) / W * g_w), g_w - 1)] += 1
density = gaussian_filter(grid, sigma=CONFIG["SIGMA_CELLS"])
density *= N / density.sum()

T = CONFIG["TILE"]; stride = round(T * (1 - CONFIG["OVERLAP"]))
xs = starts(W, T, stride); ys = starts(H, T, stride)

def tile_score(x0, y0):
    x1, y1 = x0 + T, y0 + T
    ci0, cj0 = int(np.floor(x0 / c)), int(np.floor(y0 / c))
    ci1, cj1 = min(int(np.ceil(x1 / c)), g_w), min(int(np.ceil(y1 / c)), g_h)
    return density[cj0:cj1, ci0:ci1].sum()

scores = np.array([[tile_score(x0, y0) for x0 in xs] for y0 in ys])
sel_tau = scores >= CONFIG["TAU"]
K_tau = int(sel_tau.sum())

# cell-level mask: a cell is "marked" if its density pushes a covering tile over tau.
cell_sel = np.zeros((g_h, g_w), dtype=bool)
for j, y0 in enumerate(ys):
    for i, x0 in enumerate(xs):
        if not sel_tau[j, i]:
            continue
        ci0, cj0 = int(np.floor(x0 / c)), int(np.floor(y0 / c))
        ci1, cj1 = min(int(np.ceil((x0 + T) / c)), g_w), min(int(np.ceil((y0 + T) / c)), g_h)
        cell_sel[cj0:cj1, ci0:ci1] = True

cell_mask = cell_sel.copy()
for _ in range(CONFIG["DILATE_CELLS"]):
    cell_mask = binary_dilation(cell_mask, structure=np.ones((3, 3)))
sel_dil = np.zeros_like(sel_tau)
for j, y0 in enumerate(ys):
    for i, x0 in enumerate(xs):
        ci0, cj0 = int(np.floor(x0 / c)), int(np.floor(y0 / c))
        ci1, cj1 = min(int(np.ceil((x0 + T) / c)), g_w), min(int(np.ceil((y0 + T) / c)), g_h)
        if cell_mask[cj0:cj1, ci0:ci1].any():
            sel_dil[j, i] = True
K_dil = int(sel_dil.sum())
n_tiles = len(xs) * len(ys)
print(f"N total tiles {n_tiles}, K(tau) {K_tau}, K(dilated) {K_dil}")
print("dilation growth factor:", round(K_dil / max(K_tau, 1), 2))

# Compute safe label positions to avoid collisions on overlapping edge tiles
# Offset strategy: for overlapping columns/rows, shift labels outward
label_offsets = {}
for j, y0 in enumerate(ys):
    for i, x0 in enumerate(xs):
        cx, cy = x0 + T/2, y0 + T/2
        # Detect edge overlaps and apply offsets
        if i == len(xs) - 2:  # column 6, second-to-last
            cx -= 30  # shift left
        elif i == len(xs) - 1:  # column 7, last
            cx += 30  # shift right
        if j == len(ys) - 2:  # row 3, second-to-last
            cy -= 25  # shift up
        elif j == len(ys) - 1:  # row 4, last
            cy += 25  # shift down
        label_offsets[(i, j)] = (cx, cy)

fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 5.9 * CM))
titles = [f"(a) density and tile scores $s(T)$",
          f"(b) $s(T) \\geq \\tau$: K = {K_tau} tiles",
          f"(c) after {CONFIG['DILATE_CELLS']}-cell dilation: K = {K_dil} tiles"]
sel_masks = [np.ones_like(sel_tau), sel_tau, sel_dil]

for ax_idx, (ax, title, selm) in enumerate(zip(axes, titles, sel_masks)):
    ax.imshow(img)
    # Show density heatmap only in panel (a)
    if ax_idx == 0:
        ax.imshow(density, cmap="gray_r", alpha=0.35, extent=(0, W, H, 0),
                  origin="upper", vmin=0)
    ax.axis("off")
    
    # Draw tile rectangles with appropriate styling per panel
    for j, y0 in enumerate(ys):
        for i, x0 in enumerate(xs):
            w_tile = min(T, W - x0)
            h_tile = min(T, H - y0)
            on_tau = sel_tau[j, i]
            on_dil = sel_dil[j, i]
            
            if ax_idx == 0:
                # Panel (a): just grid outlines, no fill
                ax.add_patch(Rectangle((x0, y0), w_tile, h_tile,
                                       ec="#999", lw=0.8, alpha=0.5, fc="none"))
            elif ax_idx == 1:
                # Panel (b): highlight selected, dim unselected
                if on_tau:
                    ax.add_patch(Rectangle((x0, y0), w_tile, h_tile,
                                           ec="black", lw=1.4, fc="#f1c40f", alpha=0.35))
                else:
                    ax.add_patch(Rectangle((x0, y0), w_tile, h_tile,
                                           ec="#999", lw=0.6, fc="none", alpha=0.3))
            else:  # ax_idx == 2
                # Panel (c): core (yellow), dilation margin (cyan with dashed border)
                if on_tau:
                    ax.add_patch(Rectangle((x0, y0), w_tile, h_tile,
                                           ec="#f39c12", lw=1.2, fc="#f1c40f", alpha=0.35))
                elif on_dil:
                    rect = Rectangle((x0, y0), w_tile, h_tile,
                                     ec="#00cec9", lw=1.0, fc="#00cec9", alpha=0.30)
                    rect.set_linestyle("--")
                    ax.add_patch(rect)
                else:
                    ax.add_patch(Rectangle((x0, y0), w_tile, h_tile,
                                           ec="#999", lw=0.6, fc="none", alpha=0.25))
    
    # Add score labels per panel
    if ax_idx == 0:
        # Panel (a): show ALL 28 tile scores
        for j, y0 in enumerate(ys):
            for i, x0 in enumerate(xs):
                v = scores[j, i]
                cx, cy = label_offsets[(i, j)]
                if v >= 1.0:
                    # Non-empty tiles: bold white pill badge
                    ax.text(cx, cy, f"{v:.1f}", ha="center", va="center",
                            fontsize=7.5, weight="bold", color="white",
                            bbox=dict(boxstyle="round,pad=0.3", fc="#2c3e50",
                                      ec="none", alpha=0.85))
                else:
                    # Empty tiles: subtle grey label
                    ax.text(cx, cy, f"{v:.1f}", ha="center", va="center",
                            fontsize=6.5, color="#7f8c8d", alpha=0.7)
    elif ax_idx == 1:
        # Panel (b): only show scores on selected tiles (>= tau)
        for j, y0 in enumerate(ys):
            for i, x0 in enumerate(xs):
                if sel_tau[j, i]:
                    v = scores[j, i]
                    cx, cy = label_offsets[(i, j)]
                    ax.text(cx, cy, f"{v:.1f}", ha="center", va="center",
                            fontsize=7, weight="bold", color="black",
                            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                                      ec="none", alpha=0.8))
    # Panel (c): NO numeric labels (visual distinction via colors only)
    
    ax.set_title(title, fontsize=8.5, pad=8)

fig.tight_layout(pad=0.3)
fig.savefig("../images/selection_dilation.pdf", bbox_inches="tight")
fig.savefig("../images/selection_dilation.png", dpi=300, bbox_inches="tight")
print("outputs: images/selection_dilation.pdf images/selection_dilation.png")
