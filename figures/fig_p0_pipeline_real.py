#!/usr/bin/env python3
"""Figure 3.1: DAT inference pipeline with real per-stage input/output
thumbnails taken from images/model_flow/ (tiny backbone, one VisDrone frame).

Layout: five stage cards left-to-right; each card holds the stage's real
OUTPUT thumbnail; the arrow into the next stage carries that output.
Stage 2 additionally shows the internal layer-by-layer activation strip
(stem_0..stem_3, neck_0, neck_1, head) of the density network.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from figstyle import setup_font, WIDTH, CM
setup_font()
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

MF = Path(__file__).resolve().parents[1] / "images" / "fig3_1_assets"

COLORS = {
    "input": "#2c7bb6",
    "density": "#d95f02",
    "select": "#009e73",
    "detect": "#882ebf",
    "merge": "#e69f00",
}

def thumb(ax, x, y, w, path, border="#999"):
    img = mpimg.imread(path)
    h = w * img.shape[0] / img.shape[1]
    im = ax.imshow(img, extent=(x, x + w, y, y + h), interpolation="bilinear",
                   zorder=5, aspect="auto")
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                 boxstyle="square,pad=0",
                                 edgecolor=border, lw=0.8, facecolor="none",
                                 zorder=6))
    return h

def card(ax, x, y, w, h, title, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.06,rounding_size=0.12",
                                edgecolor=color, lw=1.3, facecolor="white",
                                zorder=3))
    ax.text(x + w / 2, y + h - 0.10, title, ha="center", va="top",
            fontsize=8.5, fontweight="bold", color=color, zorder=7)

def arrow(ax, x1, y, x2, label=None):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y),
                                 arrowstyle="-|>", mutation_scale=11,
                                 lw=1.3, color="#444", zorder=4))
    if label:
        ax.text((x1 + x2) / 2, y + 0.06, label, ha="center", va="bottom",
                fontsize=6.8, color="#333", zorder=7)

# ---- canvas: width in axis units, tall enough for card + strip -------------
fig, ax = plt.subplots(figsize=(WIDTH, 11.5 * CM))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

CARD_W = 17.5
GAP = 2.9
N = 5
total = N * CARD_W + (N - 1) * GAP
x0 = (100 - total) / 2

# card geometry: cards occupy upper band
CARD_TOP = 97
CARD_H = 47
THUMB_W = 12.5
Y_CARD = CARD_TOP - CARD_H     # bottom of cards

xs = [x0 + i * (CARD_W + GAP) for i in range(N)]

titles = [
    "(1) Input frame",
    "(2) Density estimation",
    "(3) Tile selection",
    "(4) Tiled detection",
    "(5) Merging",
]
for xi, t, c in zip(xs, titles, COLORS.values()):
    card(ax, xi, Y_CARD, CARD_W, CARD_H, t, c)

# ---- stage thumbnails (real outputs) ---------------------------------------
tw = THUMB_W
ty = Y_CARD + 8.5

h = thumb(ax, xs[0] + (CARD_W - tw) / 2, ty, tw, MF / "stage1_input_frame.png",
          border=COLORS["input"])
ax.text(xs[0] + CARD_W / 2, ty - 1.2, "$1360{\\times}765$ frame",
        ha="center", va="top", fontsize=7, color="#555")
# small resized copy in corner of stage-1 card
thumb(ax, xs[0] + CARD_W - 5.4, ty + h + 1.2, 4.4, MF / "stage1_input_resized_512.png",
      border=COLORS["input"])
ax.text(xs[0] + CARD_W - 3.2, ty + h + 0.9, "resize\n$512^2$", ha="center",
        va="bottom", fontsize=6.2, color="#666")

thumb(ax, xs[1] + (CARD_W - tw) / 2, ty, tw, MF / "stage2_density_grid.png",
      border=COLORS["density"])
ax.text(xs[1] + CARD_W / 2, ty - 1.2,
        "$\\tilde{D}$: 32-px cells\ncost $C_{\\mathrm{dens}}$",
        ha="center", va="top", fontsize=7, color="#555")

thumb(ax, xs[2] + (CARD_W - tw) / 2, ty, tw, MF / "stage3_selected_tiles.png",
      border=COLORS["select"])
ax.text(xs[2] + CARD_W / 2, ty - 1.2, "$s(T)\\geq\\tau$, dilate $d{=}2$\n$K$ of $N(I;t)$ tiles",
        ha="center", va="top", fontsize=7, color="#555")

thumb(ax, xs[3] + (CARD_W - tw) / 2, ty, tw, MF / "stage4_gt_boxes_on_selected_tiles.png",
      border=COLORS["detect"])
ax.text(xs[3] + CARD_W / 2, ty - 1.2, "YOLOv8s per tile,\nresize $640^2$",
        ha="center", va="top", fontsize=7, color="#555")

thumb(ax, xs[4] + (CARD_W - tw) / 2, ty, tw, MF / "stage5_gt_boxes_merged.png",
      border=COLORS["merge"])
ax.text(xs[4] + CARD_W / 2, ty - 1.2, "seam stitching\n+ class NMS",
        ha="center", va="top", fontsize=7, color="#555")

# ---- arrows between stages ---------------------------------------------------
Y_ARR = Y_CARD + CARD_H - 1.5   # near top of cards, above thumbnails
labels = ["$512{\\times}512$", "$\\tilde{D}, G_s$", "$K$ tiles", "boxes"]
for i in range(4):
    arrow(ax, xs[i] + CARD_W, Y_ARR, xs[i + 1], labels[i])

# bypass: native-resolution crops from stage 1 to stage 4 (below cards)
yb = Y_CARD - 3.5
xc1 = xs[0] + CARD_W / 2
xc4 = xs[3] + CARD_W / 2
ax.plot([xc1, xc1], [Y_CARD, yb], color="#444", lw=1.1, zorder=2)
ax.plot([xc1, xc4], [yb, yb], color="#444", lw=1.1, zorder=2)
ax.add_patch(FancyArrowPatch((xc4, yb), (xc4, Y_CARD), arrowstyle="-|>",
                             mutation_scale=11, lw=1.1, color="#444", zorder=2))
ax.text((xc1 + xc4) / 2, yb - 0.5, "native-resolution crops", ha="center",
        va="top", fontsize=6.8, color="#333")

# ---- density-net layer strip (stage 2 internals) -----------------------------
strip_y = yb - 13.5
layers = [("stem_0", "stem$_0$"), ("stem_1", "stem$_1$"), ("stem_2", "stem$_2$"),
          ("stem_3", "stem$_3$"), ("neck_0", "neck$_0$"), ("neck_1", "neck$_1$"),
          ("head", "head")]
sw = 8.2
sgap = 1.6
strip_w = len(layers) * sw + (len(layers) - 1) * sgap
sx0 = xs[1] + (CARD_W - strip_w) / 2

ax.plot([xs[1] + CARD_W / 2, xs[1] + CARD_W / 2],
        [strip_y + sw + 2.8, yb - 1.5], color="#999", lw=0.8, zorder=1)
ax.text(sx0 - 1.2, strip_y + sw + 5.6, "inside the density network:",
        ha="right", va="center", fontsize=7, color="#666", style="italic")

for i, (dirname, lab) in enumerate(layers):
    sx = sx0 + i * (sw + sgap)
    img = mpimg.imread(MF / f"stage2_layer_{dirname}_mean.png")
    ax.imshow(img, extent=(sx, sx + sw, strip_y, strip_y + sw),
              interpolation="bilinear", zorder=5, aspect="auto")
    ax.add_patch(FancyBboxPatch((sx, strip_y), sw, sw,
                                 boxstyle="square,pad=0",
                                 edgecolor="#bbb", lw=0.7,
                                 facecolor="none", zorder=6))
    ax.text(sx + sw / 2, strip_y - 0.7, lab, ha="center", va="top",
            fontsize=6.5, color="#555")
    if i < len(layers) - 1:
        ax.add_patch(FancyArrowPatch((sx + sw + 0.15, strip_y + sw / 2),
                                     (sx + sw + sgap - 0.15, strip_y + sw / 2),
                                     arrowstyle="-|>", mutation_scale=7,
                                     lw=0.8, color="#999", zorder=4))
ax.text(sx0 - 1.2, strip_y + sw / 2, "channel mean\nactivations", ha="right",
        va="center", fontsize=6.5, color="#666")

fig.tight_layout(pad=0.4)
fig.savefig("../images/pipeline_real.pdf")
fig.savefig("../images/pipeline_real.png", dpi=300)
print("outputs: ../images/pipeline_real.pdf ../images/pipeline_real.png")
