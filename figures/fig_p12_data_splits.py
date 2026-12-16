#!/usr/bin/env python3
"""P12: Which split is used for what (Section 3.6)."""

from figstyle import setup_font, WIDTH, illustrative, CM

setup_font()
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

CONFIG = {
    "SPLITS": [
        ("train", "6,471 images"),
        ("test-dev", "1,610 images, public labels"),
        ("val", "548 images"),
    ],
    "USES": [
        "detector trained on tiles",
        "density network trained",
        r"threshold $\tau^{*}$ solved",
        "final evaluation (AP, AR, cost)",
    ],
}

fig, ax = plt.subplots(figsize=(WIDTH, 6.8 * CM))
ax.set_xlim(0, 100)
ax.set_ylim(0, 30)
ax.axis("off")

split_y = {"train": 24, "val": 16.5, "test-dev": 8}
use_y = [23, 18, 13, 8]

for name, detail in CONFIG["SPLITS"]:
    y = split_y[name]
    ax.add_patch(
        FancyBboxPatch(
            (2, y - 2.4),
            30,
            4.8,
            boxstyle="round,pad=0.2,rounding_size=0.5",
            ec="black",
            fc="0.92",
        )
    )
    ax.text(17, y, f"{name}\n{detail}", ha="center", va="center", fontsize=9)

for u, y in zip(CONFIG["USES"], use_y):
    ax.add_patch(
        FancyBboxPatch(
            (58, y - 1.8),
            40,
            3.6,
            boxstyle="round,pad=0.2,rounding_size=0.5",
            ec="black",
            fc="white",
        )
    )
    ax.text(78, y, u, ha="center", va="center", fontsize=9)


def arrow(x0, y0, x1, y1):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.1)
    )


arrow(32.5, 24.5, 57.5, 23.5)  # train -> detector
arrow(32.5, 23.2, 57.5, 18.2)  # train -> density
arrow(32.5, 8, 57.5, 13.2)  # val -> threshold
arrow(32.5, 16.5, 57.5, 8)  # test-dev -> evaluation

# dashed frame around test-dev: evaluation-only, never used for tuning
ax.add_patch(
    Rectangle(
        (0.8, split_y["test-dev"] - 3),
        33.4,
        6,
        ec="black",
        fc="none",
        lw=0.8,
        linestyle="--",
    )
)

fig.tight_layout()
fig.savefig("../images/data_splits.pdf")
fig.savefig("../images/data_splits.png", dpi=300)
print("outputs: images/data_splits.pdf images/data_splits.png")
