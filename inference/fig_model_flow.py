#!/usr/bin/env python3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from figstyle import setup_font, CM  # noqa: E402

setup_font()

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--flow", default="model_flow")
FLOW = Path(__file__).resolve().parents[1] / "images" / _ap.parse_args().flow
OUT = Path(__file__).resolve().parents[1] / "images"


def load(p):
    return np.asarray(Image.open(FLOW / p))


ARROW_KW = dict(arrowstyle="-|>", lw=1.4, color="0.25", mutation_scale=14, shrinkA=2, shrinkB=2)

# Row 1: density network
stages_r1 = [
    ("input/frame_rgb.png", "Input frame", "$1360\\times765$" if False else "$1920\\times1080$"),
    ("input/input_512.png", "Resize", "$512\\times512$"),
    ("stem_0/max.png", "Stem 1", "s2, 16ch"),
    ("stem_1/max.png", "Stem 2", "s2, 32ch"),
    ("stem_2/max.png", "Stem 3", "s2, 64ch"),
    ("stem_3/max.png", "Stem 4", "s2, 64ch"),
    ("neck_0/max.png", "Neck 1", "s1, 64ch"),
    ("neck_1/max.png", "Neck 2", "s1, 64ch"),
    ("head/density_raw.png", "Head", "$1{\\times}1$ conv"),
    ("density/density_grid.png", "$\\tilde{D}$", "$34\\times60$"),
]
# Row 2: tiling + detection
stages_r2 = [
    ("tiles/selected_tiles.png", "Tile selection", f"from $\\tilde{{D}}$"),
    ("detect/raw_detections.png", "Per-tile YOLO", "220 boxes"),
    ("merge/merged_detections.png", "Merge", "216 boxes"),
]

cols = len(stages_r1)
fig, axs = plt.subplots(2, cols, figsize=(CM * 2.3, CM * 0.92))

for i, (path, title, sub) in enumerate(stages_r1):
    ax = axs[0][i]
    ax.imshow(load(path))
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(sub, fontsize=6.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)

for i, (path, title, sub) in enumerate(stages_r2):
    ax = axs[1][i]
    ax.imshow(load(path))
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(sub, fontsize=6.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.6)
for ax in axs[1][len(stages_r2) :]:
    ax.axis("off")

# arrows row 1
for i in range(cols - 1):
    a, b = axs[0][i], axs[0][i + 1]
    fig.add_artist(
        mpatches.FancyArrowPatch(
            (a.get_position().x1 + 0.002, 0.80),
            (b.get_position().x0 - 0.002, 0.80),
            transform=fig.transFigure,
            **ARROW_KW,
        )
    )

# wrap-around arrow: end of row 1 -> start of row 2
a = axs[0][cols - 1]
b = axs[1][0]
fig.add_artist(
    mpatches.FancyArrowPatch(
        (a.get_position().x1 + 0.010, 0.68),
        (b.get_position().x0 - 0.030, 0.34),
        transform=fig.transFigure,
        connectionstyle="arc3,rad=-0.22",
        **ARROW_KW,
    )
)

# arrows row 2
for i in range(len(stages_r2) - 1):
    a, b = axs[1][i], axs[1][i + 1]
    fig.add_artist(
        mpatches.FancyArrowPatch(
            (a.get_position().x1 + 0.002, 0.32),
            (b.get_position().x0 - 0.002, 0.32),
            transform=fig.transFigure,
            **ARROW_KW,
        )
    )

fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.05, wspace=0.05, hspace=0.30)
suffix = "" if FLOW.name == "model_flow" else "_" + FLOW.name.split("model_flow")[-1].lstrip("_")
fig.savefig(OUT / f"model_flow{suffix}.pdf")
fig.savefig(OUT / f"model_flow{suffix}.png", dpi=300)
print(f"outputs: images/model_flow{suffix}.pdf images/model_flow{suffix}.png")
