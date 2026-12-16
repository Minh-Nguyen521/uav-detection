#!/usr/bin/env python3
"""P6: Fragmentation and merging at tile seams (Sections 2.2.3, 3.5.1).

Three panels showing raw per-tile detections, standard NMS, and boundary-aware
merging. Colours encode provenance: dashed green = ground truth, solid blue =
tile 1 predictions, solid red = tile 2 predictions, thick purple = stitched.
"""
from figstyle import setup_font, WIDTH, CM
setup_font()
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

CONFIG = {
    "TILE": 256, "OVERLAP": 51,
    "VEHICLE": (215, 100, 90, 40),   # ground truth, straddles tile 1 right edge
    "SMALL": (250, 200, 20, 20),     # small object inside the overlap band
    "DUPLICATE_JITTER": 3,
}
T = CONFIG["TILE"]; OV = CONFIG["OVERLAP"]
seam = T                 # right edge of tile 1 (tile 2 starts at T - OV)
x2 = T - OV

GT_C = "#2ca02c"         # green, ground truth
T1_C = "#1f77b4"         # blue, tile 1
T2_C = "#d62728"         # red, tile 2
ST_C = "#6a0dad"         # purple, stitched


def draw_base(ax):
    ax.set_xlim(-10, 2 * T - OV + 10); ax.set_ylim(2 * T, -60)
    ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), T, T, ec="0.4", fc="none", lw=1.0))
    ax.add_patch(Rectangle((x2, 0), T, T, ec="0.4", fc="none", lw=1.0))
    ax.add_patch(Rectangle((x2, 0), OV, T, fc="grey", alpha=0.12, ec="none"))
    # overlap label above the top border with a bracket
    ax.plot([x2, x2, x2 + OV, x2 + OV], [-24, -34, -34, -24],
            color="0.4", lw=0.8)
    ax.text(x2 + OV / 2, -42, f"overlap ({OV} px)", ha="center", va="bottom",
            fontsize=8, color="0.3")
    # tile names cleanly below the bottom border
    ax.text(T / 2, T + 26, "Tile 1", ha="center", va="top", fontsize=9)
    ax.text(x2 + T / 2, T + 26, "Tile 2", ha="center", va="top", fontsize=9)


def gt_boxes(ax):
    vx, vy, vw, vh = CONFIG["VEHICLE"]
    ax.add_patch(Rectangle((vx, vy), vw, vh, ec=GT_C, fc="none", lw=1.8,
                           linestyle="--", zorder=6))
    sx, sy, sw, sh = CONFIG["SMALL"]
    ax.add_patch(Rectangle((sx, sy), sw, sh, ec=GT_C, fc="none", lw=1.8,
                           linestyle="--", zorder=6))


vx, vy, vw, vh = CONFIG["VEHICLE"]
frag1 = (vx, vy, seam - vx, vh)                      # part left of seam
frag2 = (seam, vy, vx + vw - seam, vh)               # part right of seam
sx, sy, sw, sh = CONFIG["SMALL"]
dj = CONFIG["DUPLICATE_JITTER"]
dup1 = (sx, sy, sw, sh); dup2 = (sx + dj, sy + dj, sw, sh)


def iou(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


stitched = (vx, vy, vw, vh)
iou_st = iou(stitched, CONFIG["VEHICLE"])
iou_frags = iou(frag1, frag2)
print(f"IoU(fragment1, fragment2) = {iou_frags:.3f}")
print(f"IoU(stitched, ground truth) = {iou_st:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 6.2 * CM))
labels = ["(a) raw per-tile detections", "(b) standard NMS only",
          "(c) boundary-aware merging"]
for ax, lab in zip(axes, labels):
    draw_base(ax); gt_boxes(ax)
    ax.set_title(lab, fontsize=9)

# (a) raw per-tile detections
ax = axes[0]
ax.add_patch(Rectangle(frag1[:2], frag1[2], frag1[3], ec=T1_C, fc=T1_C,
                       alpha=0.25, lw=1.6, zorder=4))
ax.add_patch(Rectangle(frag2[:2], frag2[2], frag2[3], ec=T2_C, fc=T2_C,
                       alpha=0.25, lw=1.6, zorder=4))
ax.add_patch(Rectangle(dup1[:2], dup1[2], dup1[3], ec=T1_C, fc="none",
                       lw=1.6, zorder=5))
ax.add_patch(Rectangle(dup2[:2], dup2[2], dup2[3], ec=T2_C, fc="none",
                       lw=1.6, zorder=5))
ax.text(0.5, -0.08, r"IoU(fragment$_1$, fragment$_2$) $\approx$ 0",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.5)

# (b) standard NMS
ax = axes[1]
ax.add_patch(Rectangle(frag1[:2], frag1[2], frag1[3], ec=T1_C, fc=T1_C,
                       alpha=0.25, lw=1.6, zorder=4))
ax.add_patch(Rectangle(frag2[:2], frag2[2], frag2[3], ec=T2_C, fc=T2_C,
                       alpha=0.25, lw=1.6, zorder=4))
ax.add_patch(Rectangle(dup1[:2], dup1[2], dup1[3], ec=T1_C, fc="none",
                       lw=1.6, zorder=5))
ax.text(0.5, -0.08, "1 object lost, 2 false positives",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.5)

# (c) boundary-aware merging
ax = axes[2]
ax.add_patch(Rectangle(stitched[:2], stitched[2], stitched[3], ec=ST_C,
                       fc=ST_C, alpha=0.3, lw=2.2, zorder=5))
ax.add_patch(Rectangle(dup1[:2], dup1[2], dup1[3], ec=T1_C, fc="none",
                       lw=1.6, zorder=5))
ax.text(0.5, -0.08, r"IoU($B_{\mathrm{stitched}}$, $B_{\mathrm{gt}}$) = 1.00",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.5)

handles = [
    Line2D([0], [0], color=GT_C, ls="--", lw=1.8, label="ground truth"),
    Line2D([0], [0], color=T1_C, ls="-", lw=1.8, label="tile 1 prediction"),
    Line2D([0], [0], color=T2_C, ls="-", lw=1.8, label="tile 2 prediction"),
    Line2D([0], [0], color=ST_C, ls="-", lw=2.2, label="stitched detection"),
]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5,
           frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig("../images/merging_schema.pdf")
fig.savefig("../images/merging_schema.png", dpi=300)
print("outputs: images/merging_schema.pdf images/merging_schema.png")
