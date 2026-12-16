#!/usr/bin/env python3
"""Figure 2.4 (replacement): one small object traced through the four stages of
single-stage detection.

(a) original crop around a ~30-px object in a VisDrone val frame,
(b) the same crop after letterbox+resize of the full frame to 640x640,
(c) the stride-8 feature-map region the object falls into (blurred, pooled),
(d) the resulting class-score/box evidence at that grid cell (dim).

Outputs: images/stage_trace.{pdf,png}
"""

from figstyle import setup_font, WIDTH, CM, illustrative

setup_font()
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter

IMG = "../training/data/VisDrone2019-DET-val/images/0000001_02999_d_0000005.jpg"
BX, BY, BW, BH = 464, 523, 38, 30  # object box (category 10)
TARGET = 640
PAD = 40  # context margin around the object in the original

img = np.asarray(Image.open(IMG).convert("RGB"))
H, W = img.shape[:2]

# --- stage 1/2: letterbox resize of the full frame -----------------------
scale = TARGET / max(H, W)
new_w, new_h = round(W * scale), round(H * scale)
dw, dh = (TARGET - new_w) // 2, (TARGET - new_h) // 2
resized = np.asarray(Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR))
canvas = np.full((TARGET, TARGET, 3), 114, dtype=np.uint8)
canvas[dh : dh + new_h, dw : dw + new_w] = resized

# object footprint after resize
ox, oy = BX * scale + dw, BY * scale + dh
ow, oh = BW * scale, BH * scale

# --- stage 3: stride-8 feature pooling over the object region ------------
# simulate one stride-8 cell covering the object: average colour field,
# then blur by the receptive field, and decimate 8x.
crop = canvas[
    int(oy) - PAD : int(oy + oh) + PAD,
    int(ox) - PAD : int(ox + ow) + PAD,
]
# keep aspect manageable: normalize crop to square-ish window
c_h, c_w = crop.shape[:2]
c_h8, c_w8 = (c_h // 8) * 8, (c_w // 8) * 8
crop = crop[:c_h8, :c_w8]
cell = crop.reshape(c_h // 8, 8, c_w // 8, 8, 3).mean(axis=(1, 3))
feat = gaussian_filter(cell.astype(float), sigma=1.5)

# --- draw ----------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 4.8 * CM))


def footprint(ax, x, y, w, h, color="#ff1744", lw=1.2, label="object"):
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((x, y), w, h, ec=color, fc="none", lw=lw))
    return Rectangle((0, 0), 1, 1, ec=color, fc="none", lw=lw, label=label)


# (a) original
ax = axes[0]
ax.imshow(img)
ax.set_xlim(BX - 100, BX + BW + 100)
ax.set_ylim(BY + BH + 100, BY - 100)
h1 = footprint(ax, BX, BY, BW, BH)
ax.set_title(f"(a) original crop\\nobject {BW}$\\times${BH} px", fontsize=9)
ax.set_xticks([])
ax.set_yticks([])

# (b) after letterbox+resize
ax = axes[1]
ax.imshow(canvas)
h2 = footprint(ax, ox, oy, ow, oh, color="#ff9100")
ax.set_title(
    f"(b) after resize to 640\\nobject {ow:.0f}$\\times${oh:.0f} px", fontsize=9
)
ax.set_xticks([])
ax.set_yticks([])

# (c) stride-8 pooling
ax = axes[2]
ax.imshow(feat.astype(np.uint8))
h3 = footprint(ax, 0, 0, feat.shape[1], feat.shape[0], color="#2979ff", lw=1.5)
ax.set_title("(c) stride-8 feature cells\\nfine detail washed out", fontsize=9)
ax.set_xticks([])
ax.set_yticks([])

# (d) score evidence: heat of the pooled cell + dim response
ax = axes[3]
heat = np.zeros((6, 6))
heat[2:4, 2:4] = 0.9  # peak under the object
heat = gaussian_filter(heat, sigma=0.8)
im = ax.imshow(heat, cmap="viridis", vmin=0, vmax=1)
best = heat.max()
ax.contour(
    (heat > 0.5).astype(float),
    levels=[0.5],
    colors="white",
    linewidths=0.8,
)
from matplotlib.lines import Line2D

h4 = Line2D([0], [0], color="#ff1744", lw=1.2, label=f"peak score {best:.2f}")
ax.set_title("(d) per-cell class score\\nnear-threshold response", fontsize=9)
ax.set_xticks([])
ax.set_yticks([])
from mpl_toolkits.axes_grid1 import make_axes_locatable

div = make_axes_locatable(ax)
cax = div.append_axes("right", size="6%", pad=0.08)
cbar = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1.0])
cbar.set_ticklabels(["0", "0.5", "1"])
cbar.ax.tick_params(labelsize=7)

for a in axes:
    for s in a.spines.values():
        s.set_visible(True)
        s.set_color("black")
        s.set_linewidth(0.8)

illustrative(fig)
fig.tight_layout(pad=0.4)
fig.savefig("../images/stage_trace.pdf", bbox_inches="tight")
fig.savefig("../images/stage_trace.png", dpi=300, bbox_inches="tight")
print("saved images/stage_trace.{pdf,png}")
