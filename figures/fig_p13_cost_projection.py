#!/usr/bin/env python3
"""P13: Measured GFLOPs per frame (Section 3.7)."""

from figstyle import setup_font, WIDTH, CM

setup_font()
import matplotlib.pyplot as plt

# Measured from full test-dev eval (ShuffleNet density, tile 512, overlap 0.2)
# Source: training/results/tiling_visdrone_testdev_full.json (final run)
rows = [
    ("whole frame (1 pass)", 3.6, 0),
    ("uniform 512-px tiling", 38.0, 0),
    ("DAT-lean (ShuffleNet)", 22.1, 0.25),
    ("DAT-balanced (ShuffleNet)", 26.0, 0.25),
    ("DAT-safe (+explore)", 31.6, 0.25),
]
uni = 38.0
for name, det, dens in rows:
    tot = det + dens
    print(f"{name}: {tot:.1f} GFLOPs ({(1 - tot / uni) * 100:.1f}% saving vs uniform)")

from matplotlib.patches import Patch

fig, ax = plt.subplots(figsize=(WIDTH, 8 * CM))
ypos = list(range(len(rows)))[::-1]
for y, (name, det, dens) in zip(ypos, rows):
    ax.barh(y, det, color="white", ec="black")
    if dens:
        ax.barh(y, dens, left=det, color="white", ec="black", hatch="//")
    tot = det + dens
    sv = (1 - tot / uni) * 100
    ax.text(
        tot + 0.8,
        y,
        f"{tot:.0f}" + (f"  ({sv:.0f}% saved)" if sv > 0 else ""),
        va="center",
        fontsize=8.5,
    )
ax.set_yticks(ypos)
ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
ax.set_xlabel("GFLOPs per frame")
ax.set_xlim(0, uni * 1.28)
ax.grid(True, axis="x", alpha=0.3)
legend_items = [
    Patch(facecolor="white", edgecolor="black", label="detector passes"),
    Patch(facecolor="white", edgecolor="black", hatch="//", label="density pass"),
]
ax.legend(
    handles=legend_items,
    loc="upper right",
    fontsize=8,
    frameon=False,
    bbox_to_anchor=(1.0, 0.55),
)
fig.tight_layout()
fig.savefig("../images/cost_projection.pdf")
fig.savefig("../images/cost_projection.png", dpi=300)
print("outputs: images/cost_projection.pdf images/cost_projection.png")
