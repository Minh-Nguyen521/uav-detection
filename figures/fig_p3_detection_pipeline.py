#!/usr/bin/env python3
"""P3: Detection pipeline schematic (Section 2.1.3), left-to-right flow.

Fixed: arrows point left-to-right, stage text fits inside boxes, bottom
annotations are placed at staggered heights so they never overlap.
"""
from figstyle import setup_font, WIDTH, CM
setup_font()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(WIDTH, 7.2 * CM))
ax.set_xlim(0, 100)
ax.set_ylim(-1.5, 26)
ax.axis("off")

STAGES = [
    dict(label="Preprocessing", body="Resize frame\n1360x765 to\n640x640",
         note="small objects\nshrink to ~10 px"),
    dict(label="Feature extraction", body="Backbone + FPN\nstrides 8, 16, 32\nfeature maps\n80x80, 40x40, 20x20",
         note="each stride averages\nout objects smaller\nthan it"),
    dict(label="Dense prediction", body="One class-score vector\nand box offsets per cell\n~8400 predictions",
         note="most predictions\nmatch nothing"),
    dict(label="Postprocessing", body="Confidence threshold\n+ NMS\nfinal detections",
         note="small duplicate boxes\nmay suppress each other"),
]

BW, BH = 20.5, 12.5          # box width/height in axis units
GAP = 4.5                    # gap between boxes
YBOX = 16.0                  # box vertical centre
NOTE_Y = [4.0, 2.4, 0.8]     # staggered note baselines (top to bottom)

xs = []
x = GAP
for st in STAGES:
    xs.append(x)
    x += BW + GAP
assert xs[-1] + BW <= 100 + 0.01, xs[-1] + BW

# Boxes
for x0, st in zip(xs, STAGES):
    rect = FancyBboxPatch((x0, YBOX - BH / 2), BW, BH,
                          boxstyle="round,pad=0.15,rounding_size=0.5",
                          ec="black", fc="white", lw=1.1)
    ax.add_patch(rect)
    ax.text(x0 + BW / 2, YBOX + BH / 2 - 1.6, st["label"],
            ha="center", va="top", fontsize=9)
    ax.text(x0 + BW / 2, YBOX - 1.2, st["body"],
            ha="center", va="top", fontsize=7.5, linespacing=1.35)

# Arrows between boxes, left to right
for i in range(len(xs) - 1):
    xa = xs[i] + BW
    xb = xs[i + 1]
    ax.annotate("", xy=(xb, YBOX), xytext=(xa, YBOX),
                arrowprops=dict(arrowstyle="-|>", lw=1.4,
                                color="black", shrinkA=0, shrinkB=0))

# Staggered notes under each box, connected by a thin line to the box
for x0, st in zip(xs, STAGES):
    cx = x0 + BW / 2
    ax.plot([cx, cx], [YBOX - BH / 2, NOTE_Y[0] + 1.9], lw=0.7, color="black")
    ax.text(cx, NOTE_Y[0] + 1.7, st["note"], ha="center", va="top",
            fontsize=7, linespacing=1.3, color="black",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="grey", lw=0.6))

fig.tight_layout(pad=0.4)
fig.savefig("../images/detection_pipeline.pdf")
fig.savefig("../images/detection_pipeline.png", dpi=300)
print("outputs: ../images/detection_pipeline.pdf ../images/detection_pipeline.png")
