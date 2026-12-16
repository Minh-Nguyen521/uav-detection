#!/usr/bin/env python3
"""P9: Tiny CNN block diagram (Section 3.3.2, Figure 3.4).

Slab-stack layout after the user's design. Units are inches on a 14x4.2 in
canvas. Outputs: images/tiny_cnn.{pdf,png}.
"""

from figstyle import setup_font

setup_font()
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"

fig, ax = plt.subplots(figsize=(9, 3.1), dpi=300)
ax.set_xlim(0, 16.8)
ax.set_ylim(-2.6, 2.5)
ax.axis("off")


def draw_slab_stack(
    ax, x, y_center, w, h, n_slabs=4, dx=0.11, dy=0.09, facecolor="#d5bd98"
):
    for i in range(n_slabs - 1, -1, -1):
        rect = patches.Rectangle(
            (x + i * dx, y_center - h / 2 + i * dy),
            w,
            h,
            linewidth=1.0,
            edgecolor="#2b2b2b",
            facecolor=facecolor,
            zorder=10 - i,
        )
        ax.add_patch(rect)


def draw_arrow(ax, x1, x2, y, top_text, bottom_text=None):
    ax.annotate(
        "",
        xy=(x2, y),
        xytext=(x1, y),
        arrowprops=dict(
            arrowstyle="->,head_width=0.25,head_length=0.35", lw=1.5, color="black"
        ),
        zorder=20,
    )
    xm = (x1 + x2) / 2
    ax.text(
        xm, y + 0.18, top_text, ha="center", va="bottom", fontsize=11.5, linespacing=1.2
    )
    if bottom_text:
        ax.text(
            xm,
            y - 0.18,
            bottom_text,
            ha="center",
            va="top",
            fontsize=10.5,
            color="#333333",
        )


# 1. Input image (3 x 512 x 512)
draw_slab_stack(
    ax, 0.3, 0.0, 1.5, 2.5, n_slabs=3, dx=0.08, dy=0.08, facecolor="#c8d6e5"
)
ax.text(
    1.15,
    1.55,
    "Input\n$3\\times 512\\times 512$",
    ha="center",
    va="bottom",
    fontsize=12,
    weight="bold",
)

# Kernel on input
k1 = patches.Rectangle(
    (1.1, 0.2),
    0.4,
    0.4,
    linewidth=1.8,
    edgecolor="#f1c40f",
    facecolor="#f9e79f",
    alpha=0.7,
    zorder=15,
)
ax.add_patch(k1)

# Arrow 1: Stem 1 (x1)
draw_arrow(
    ax,
    2.15,
    3.65,
    0.0,
    "$\\mathbf{\\times 1}$ block\nConv-BN-ReLU\n$k=3, s=2$",
    "480 params",
)

# 2. Stem 1 Output (16 x 256 x 256)
draw_slab_stack(ax, 3.8, 0.0, 1.3, 2.0, n_slabs=4)
ax.text(4.6, -1.25, "$16\\times 256\\times 256$", ha="center", va="top", fontsize=12)

# Receptive field dashed lines
ax.plot([1.5, 4.2], [0.6, 0.35], "--", color="#555555", lw=0.9, zorder=18)
ax.plot([1.5, 4.2], [0.2, 0.05], "--", color="#555555", lw=0.9, zorder=18)
k2 = patches.Rectangle(
    (4.2, 0.05),
    0.3,
    0.3,
    linewidth=1.8,
    edgecolor="#f1c40f",
    facecolor="#f9e79f",
    alpha=0.7,
    zorder=15,
)
ax.add_patch(k2)

# Arrow 2: Stem 2-4 (x3)
draw_arrow(
    ax,
    5.55,
    7.35,
    0.0,
    "$\\mathbf{\\times 3}$ blocks\nConv-BN-ReLU\n$k=3, s=2$",
    "2,352 params each",
)

# 3. Stem 2-4 Output (16 x 32 x 32 via 128 -> 64 -> 32)
draw_slab_stack(ax, 7.5, 0.0, 1.0, 1.35, n_slabs=4)
ax.text(
    8.15,
    -1.0,
    "$16\\times 32\\times 32$\n$(128^2 \\rightarrow 64^2 \\rightarrow 32^2)$",
    ha="center",
    va="top",
    fontsize=11.5,
)

# Arrow 3: Refinement 1-2 (x2)
draw_arrow(
    ax,
    9.0,
    10.8,
    0.0,
    "$\\mathbf{\\times 2}$ blocks\nConv-BN-ReLU\n$k=3, s=1$",
    "2,352 params each",
)

# 4. Refinement Output (16 x 32 x 32)
draw_slab_stack(ax, 10.95, 0.0, 1.0, 1.35, n_slabs=4)
ax.text(11.6, -1.0, "$16\\times 32\\times 32$", ha="center", va="top", fontsize=12)

# Arrow 4: 1x1 Head
draw_arrow(ax, 12.45, 13.95, 0.0, "$1\\times 1$ Head\n$k=1, s=1$", "34 params")

# 5. Output Maps (\tilde{D} and G_s)
x_out = 14.15
grid_y, grid_x = np.mgrid[-1:1:16j, -1:1:16j]
heatmap_d = np.exp(-(grid_x**2 + grid_y**2) * 2.5) + 0.5 * np.exp(
    -((grid_x - 0.5) ** 2 + (grid_y + 0.4) ** 2) * 4
)
heatmap_g = np.exp(-((grid_x + 0.3) ** 2 + (grid_y - 0.3) ** 2) * 2.0)

ax.imshow(
    heatmap_d,
    extent=[x_out, x_out + 1.25, 0.15, 1.4],
    cmap="YlOrRd",
    origin="lower",
    zorder=12,
)
ax.add_patch(
    patches.Rectangle(
        (x_out, 0.15), 1.25, 1.25, fill=False, edgecolor="black", lw=1.2, zorder=13
    )
)
ax.text(
    x_out + 1.38, 0.775, "$\\tilde{D}$ (density)", ha="left", va="center", fontsize=12
)

ax.imshow(
    heatmap_g,
    extent=[x_out, x_out + 1.25, -1.4, -0.15],
    cmap="YlGnBu",
    origin="lower",
    zorder=12,
)
ax.add_patch(
    patches.Rectangle(
        (x_out, -1.4), 1.25, 1.25, fill=False, edgecolor="black", lw=1.2, zorder=13
    )
)
ax.text(x_out + 1.38, -0.775, "$G_s$ (scale)", ha="left", va="center", fontsize=12)

ax.text(
    x_out + 0.625,
    -1.6,
    "Outputs: $2\\times 32\\times 32$",
    ha="center",
    va="top",
    fontsize=12,
    weight="bold",
)


# Bottom Stage Brackets
def draw_bracket(ax, x1, x2, y, label):
    h = 0.12
    ax.plot([x1, x1, x2, x2], [y + h, y, y, y + h], color="black", lw=1.2)
    ax.text((x1 + x2) / 2, y - 0.1, label, ha="center", va="top", fontsize=12)


draw_bracket(ax, 2.15, 8.8, -1.95, "Stem: $4\\times$ Stride-2 Conv ($1 + 3$ blocks)")
draw_bracket(ax, 9.0, 12.25, -1.95, "Refinement: $2\\times$ Stride-1 Conv")
draw_bracket(ax, 12.45, 16.4, -1.95, "Head (Total: 12,274 params, 0.17 GFLOPs)")

# Legend for symbols (outside the diagram, bottom)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

legend_items = [
    Patch(facecolor="#c8d6e5", edgecolor="#2b2b2b", label="input tensor"),
    Patch(facecolor="#d5bd98", edgecolor="#2b2b2b", label="feature-map stack (slabs)"),
    Patch(
        facecolor="#f9e79f",
        edgecolor="#f1c40f",
        label="convolution kernel ($k\\times k$)",
    ),
    Line2D(
        [0], [0], color="#555555", ls="--", label="receptive field of one output cell"
    ),
]
ax.legend(
    handles=legend_items,
    loc="lower left",
    bbox_to_anchor=(0.0, -0.13),
    fontsize=11,
    frameon=False,
    ncol=2,
    handlelength=1.5,
)

plt.tight_layout()
plt.savefig("../images/tiny_cnn.pdf", bbox_inches="tight")
plt.savefig("../images/tiny_cnn.png", dpi=300, bbox_inches="tight")
print("outputs: images/tiny_cnn.pdf images/tiny_cnn.png")
