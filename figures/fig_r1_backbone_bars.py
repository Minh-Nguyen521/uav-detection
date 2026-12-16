#!/usr/bin/env python3
"""R1: Density-network backbone comparison on VisDrone test-dev.

Chart designed to make cross-backbone differences visible where the
plain recall--cost curves overlap: occupied-tile recall at FIXED skip
rates (a bar chart), so the vertical axis is purely the backbone's own
selectivity. One group per skip rate, one bar per backbone, value =
recall interpolated at that skip rate from the measured sweep.

Data source (per backbone):
  training/models/<run>/<ckpt>_best_eval-test-dev_curve.csv
  (threshold sweeps, full test-dev, 1,610 images, 256-px tiles)
"""
from figstyle import setup_font, WIDTH, CM
setup_font()
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

MODELS = [
    ("tiny",        "tiny_in512_seed42",
     "density_tiny_in512_seed42_best", "#e74c3c"),
    ("tiny-wide",   "tiny_wide_in512_seed42",
     "density_tiny_wide_in512_seed42_best", "#e67e22"),
    ("SqueezeNet",  "squeezenet_in512_seed42",
     "density_squeezenet_binary_in512_seed42_best", "#f1c40f"),
    ("MobileNetV3", "mbv3_small_in512_seed42",
     "density_mbv3_small_binary_in512_seed42_best", "#27ae60"),
    ("ShuffleNet",  "shufflenet_in512_seed42",
     "density_shufflenet_binary_in512_seed42_best", "#16a085"),
    ("EffNet-B0",   "effnet_b0_in512_seed42",
     "density_effnet_b0_binary_in512_seed42_best", "#2980b9"),
    ("ResNet-18",   "resnet18_in512_seed42",
     "density_resnet18_binary_in512_seed42_best", "#8e44ad"),
    ("ViT-Tiny",    "vit_tiny_in512_seed42",
     "density_vit_tiny_in512_seed42_best", "#c0392b"),
]
ROOT = "../training/models"

SKIP_RATES = [0.2, 0.3, 0.4, 0.5, 0.6]

# interpolate recall at each fixed skip rate
recalls = {n: [] for n, *_ in MODELS}
for name, run, stem, _ in MODELS:
    rows = list(csv.DictReader(open(f"{ROOT}/{run}/{stem}_eval-test-dev_curve.csv")))
    skip = np.array([float(r["tile_skip_rate"]) for r in rows])
    occ = np.array([float(r["occupied_tile_recall"]) for r in rows])
    order = np.argsort(skip)
    for s in SKIP_RATES:
        recalls[name].append(float(np.interp(s, skip[order], occ[order])))

fig, ax = plt.subplots(figsize=(WIDTH, 11 * CM))
x = np.arange(len(SKIP_RATES))
w = 0.8 / len(MODELS)
for k, (name, run, stem, col) in enumerate(MODELS):
    rep = json.load(open(f"{ROOT}/{run}/{stem}_eval-testdev.json"))
    g = rep.get("gflops", 0.25)
    ax.bar(x + (k - len(MODELS)/2 + 0.5) * w, recalls[name], width=w,
           color=col, edgecolor="black", linewidth=0.4,
           label=f"{name} ({g:.2f} GF)")

# annotate the per-group spread
for i, s in enumerate(SKIP_RATES):
    vals = [recalls[n][i] for n, *_ in MODELS]
    spread = (max(vals) - min(vals)) * 100
    ax.text(i, max(vals) + 0.015, f"spread {spread:.1f} pts",
            ha="center", fontsize=7.5, color="grey")

ax.set_xticks(x)
ax.set_xticklabels([f"skip = {s:.1f}" for s in SKIP_RATES])
ax.set_ylabel("Occupied-tile recall")
ax.set_ylim(0.5, 1.02)
ax.grid(True, axis="y", alpha=0.3)
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7.5, frameon=False)
ax.set_title("Backbone selectivity at fixed skip rates (test-dev, tile 256 px)",
             fontsize=8.5)
fig.tight_layout()
fig.savefig("../images/backbone_recall_bars.pdf")
fig.savefig("../images/backbone_recall_bars.png", dpi=300)
print("outputs: images/backbone_recall_bars.pdf images/backbone_recall_bars.png")
for i, s in enumerate(SKIP_RATES):
    vals = {n: recalls[n][i] for n, *_ in MODELS}
    best = max(vals, key=vals.get)
    print(f"skip {s:.1f}: best {best} {vals[best]:.3f}, "
          f"spread {(max(vals.values())-min(vals.values()))*100:.1f} pts")
