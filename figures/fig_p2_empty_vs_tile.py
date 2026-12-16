#!/usr/bin/env python3
"""P2: Empty-tile fraction and object size vs tile size (Section 1.4)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CONFIG = {
    "TILES": [128, 192, 256, 384, 512, 640],
    "E_VAL": [66.6, 49.3, 37.2, 18.1, 6.6, 2.6],
    "SHOW_TRAIN": False,
    "E_TRAIN": [74.3, 61.1, 51.1, 32.5, 18.9, 9.9],
    "MEDIAN_OBJ_PX": 22.8,
    "DETECTOR_INPUT": 640,
    "DESIGN_SIZE_PX": 32,
    "OUT_PDF": "../images/empty_vs_tile_size.pdf",
    "OUT_PNG": "../images/empty_vs_tile_size.png",
}

tiles = np.array(CONFIG["TILES"], dtype=float)
e_val = np.array(CONFIG["E_VAL"], dtype=float)
sizes = CONFIG["MEDIAN_OBJ_PX"] * CONFIG["DETECTOR_INPUT"] / tiles

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(15 / 2.54, 11 / 2.54), sharex=True)

ax1.plot(tiles, e_val, marker="o", color="black", label="validation")
if CONFIG["SHOW_TRAIN"]:
    ax1.plot(tiles, CONFIG["E_TRAIN"], marker="s", color="black",
             linestyle="--", label="training subsample")
    ax1.legend(frameon=False, fontsize=9)
i256 = CONFIG["TILES"].index(256)
ax1.plot(256, e_val[i256], marker="o", markersize=9,
         markerfacecolor="none", markeredgecolor="black")
ax1.annotate(f"256 px: {e_val[i256]:.1f}%", (256, e_val[i256]),
             textcoords="offset points", xytext=(8, 6), fontsize=9)
ax1.set_ylabel("Empty-tile fraction (%)")
ax1.grid(True, alpha=0.3)
ax1.text(0.99, 0.94, "(a)", transform=ax1.transAxes, ha="right", fontsize=10)
ax1.legend(handles=[
    Line2D([0], [0], color="black", marker="o", ls="-", lw=1.5,
           label="measured (validation split)"),
    Line2D([0], [0], color="black", ls="none", marker="o",
           markersize=9, markerfacecolor="none", markeredgecolor="black",
           label="256 px (thesis tile size)"),
], loc="upper right", fontsize=8, frameon=False)

ax2.plot(tiles, sizes, marker="o", color="black")
ax2.axhline(CONFIG["DESIGN_SIZE_PX"], color="black", linestyle=":",
            linewidth=1)
ax2.text(126, CONFIG["DESIGN_SIZE_PX"] + 1.5,
         "design value of this thesis", ha="left", fontsize=9)
for t, s in zip(tiles, sizes):
    ax2.annotate(f"{s:.1f}", (t, s), textcoords="offset points",
                 xytext=(0, 7), ha="center", fontsize=9)
ax2.set_xlabel("Tile edge (px)")
ax2.set_ylabel("Median object at network input (px)")
ax2.grid(True, alpha=0.3)
ax2.text(0.99, 0.94, "(b)", transform=ax2.transAxes, ha="right", fontsize=10)
ax2.legend(handles=[
    Line2D([0], [0], color="black", marker="o", ls="-", lw=1.5,
           label=r"median object $\times\, 640/t$"),
    Line2D([0], [0], color="black", ls=":", lw=1.2,
           label="detector competent scale (32 px)"),
], loc="upper right", fontsize=8, frameon=False)

fig.tight_layout()
fig.subplots_adjust(hspace=0.45)
fig.savefig(CONFIG["OUT_PDF"])
fig.savefig(CONFIG["OUT_PNG"], dpi=300)
print("sizes at network input:", [round(float(s), 1) for s in sizes])
print("note: E values are from the author's pilot (20% overlap); "
      "replace the lists in CONFIG if re-measured")
print("outputs:", CONFIG["OUT_PDF"], CONFIG["OUT_PNG"])
