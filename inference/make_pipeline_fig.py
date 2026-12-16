#!/usr/bin/env python3
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrow

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10,
})

COLOR_INPUT = "#2c7bb6"
COLOR_DENSITY = "#2c7bb6"
COLOR_SELECT = "#009e73"
COLOR_DETECT = "#882ebf"
COLOR_MERGE = "#e69f00"
COLOR_BASELINE = "#cccccc"
COLOR_ARROW = "#444444"

FIG_W, FIG_H = 19.5, 7.6
STAGE_WIDTH = 2.9
STAGE_HEIGHT = 3.2
SPACING = 0.75
MARGIN_L = 0.8


def add_module(ax, x, y, title, subtitle="", color="#000", width=STAGE_WIDTH,
               height=STAGE_HEIGHT, fs_title=11, fs_sub=9):
    rect = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.05,rounding_size=0.15",
                          linewidth=1.2, edgecolor=color, facecolor="white")
    ax.add_patch(rect)
    n_lines = title.count("\n") + 1
    # subtitle starts below the (possibly multi-line) title
    sub_off = 0.35 + 0.38 * n_lines + 0.12
    ax.text(x + width / 2, y + height - 0.35, title, ha="center", va="top",
            fontsize=fs_title, fontweight="bold", color=color)
    if subtitle:
        ax.text(x + width / 2, y + height - sub_off, subtitle, ha="center", va="top",
                fontsize=fs_sub, color="#555")
    return rect


def add_arrow(ax, x1, y1, x2, y2, label=None, color=COLOR_ARROW, width=0.04):
    dx, dy = x2 - x1, y2 - y1
    dist = np.hypot(dx, dy)
    if dist < 0.1:
        return
    nx, ny = dx / dist, dy / dist
    start_x, start_y = x1 + nx * 0.05, y1 + ny * 0.05
    end_x, end_y = x2 - nx * 0.05, y2 - ny * 0.05
    arrow = FancyArrow(start_x, start_y, end_x - start_x, end_y - start_y, width=width,
                       head_width=width * 3, head_length=width * 2,
                       length_includes_head=True, color=color, zorder=10)
    ax.add_patch(arrow)
    if label:
        mx, my = (start_x + end_x) / 2, (start_y + end_y) / 2
        ax.text(mx, my + 0.15, label, ha="center", va="bottom", fontsize=8.5, color="#333")


def add_bracket(ax, x_start, y, x_end, label, direction="up"):
    height = 0.4
    if direction == "up":
        pts = [(x_start, y), (x_start, y + height), (x_end, y + height), (x_end, y)]
        ax.plot([x_start, x_start, x_end, x_end], [y, y + height, y + height, y],
                color="#333", lw=1.2)
        ax.text((x_start + x_end) / 2, y + height + 0.12, label, ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")
    else:
        ax.plot([x_start, x_start, x_end, x_end], [y, y - height, y - height, y],
                color="#777", lw=1.2)
        ax.text((x_start + x_end) / 2, y - height - 0.05, label, ha="center", va="top",
                fontsize=9.5, fontweight="bold", color="#555")


def draw_heatmap(ax, x, y, w, h, intensity_map=None):
    rows, cols = 4, 7
    cell_w, cell_h = w / cols, h / rows
    if intensity_map is None:
        intensity_map = np.zeros((rows, cols))
        intensity_map[1, 2] = 0.9
        intensity_map[1, 3] = 0.8
        intensity_map[2, 4] = 0.85
        intensity_map[2, 5] = 0.75
    cmap = plt.colormaps["YlOrRd"]
    for r in range(rows):
        for c in range(cols):
            val = intensity_map[r, c]
            color = cmap(val) if val > 0 else (0.9, 0.9, 0.9, 1.0)
            ax.add_patch(Rectangle((x + c * cell_w, y + r * cell_h), cell_w, cell_h,
                                   facecolor=color, edgecolor="none",
                                   alpha=0.9 if val > 0 else 0.3))


def draw_tile_grid(ax, x, y, w, h, selected_indices=None):
    rows, cols = 4, 7
    cell_w, cell_h = w / cols, h / rows
    if selected_indices is None:
        selected_indices = [(1, 2), (1, 3), (2, 4), (2, 5)]
    for r in range(rows):
        for c in range(cols):
            is_sel = (r, c) in selected_indices
            ax.add_patch(Rectangle((x + c * cell_w, y + r * cell_h), cell_w, cell_h,
                                   facecolor="#fdc55b" if is_sel else "#f0f0f0",
                                   edgecolor="gray" if is_sel else "lightgray",
                                   linewidth=1.5 if is_sel else 0.5,
                                   alpha=0.9 if is_sel else 0.5))


fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")

Y_MAIN = FIG_H - 3.6
Y_BASELINE = 2.4

X1 = MARGIN_L
X2 = X1 + STAGE_WIDTH + SPACING
X3 = X2 + STAGE_WIDTH + SPACING
X4 = X3 + STAGE_WIDTH + SPACING
X5 = X4 + STAGE_WIDTH + SPACING

# --- STAGE 1: Input Frame ---
add_module(ax, X1, Y_MAIN, "(1) Input Frame $I$", "$W \\times H$ (e.g., $1360 \\times 765$)",
           COLOR_INPUT, fs_title=10.5, fs_sub=8.5)
draw_tile_grid(ax, X1 + 0.4, Y_MAIN + 0.6, STAGE_WIDTH - 0.8, 1.5, [])

# Split: upper branch (resize) and lower branch (native)
add_arrow(ax, X1 + STAGE_WIDTH, Y_MAIN + 2.4, X2, Y_MAIN + 2.4, "resize $512{\\times}512$")
ax.text((X1 + X2) / 2 + STAGE_WIDTH / 2 + SPACING / 2 - 0.25, Y_MAIN + STAGE_HEIGHT + 0.05,
        "aspect ratio not preserved", ha="center", va="bottom", fontsize=7.5,
        color="#666", style="italic")

# --- STAGE 2: Density Estimation ---
add_module(ax, X2, Y_MAIN, "(2) Density Estimation", "single forward pass",
           COLOR_DENSITY, fs_title=10.5, fs_sub=8.5)
draw_heatmap(ax, X2 + 0.4, Y_MAIN + 0.8, 1.0, 0.8)
ax.text(X2 + 0.9, Y_MAIN + 1.7, "$\\tilde{D}$ (density)", ha="center", fontsize=8, color="#555")
draw_heatmap(ax, X2 + 1.6, Y_MAIN + 0.8, 1.0, 0.8, np.full((4, 7), 0.35))
ax.text(X2 + 2.1, Y_MAIN + 1.7, "$G_s$ (size)", ha="center", fontsize=8, color="#555")
ax.text(X2 + STAGE_WIDTH / 2, Y_MAIN + 0.4, "32-px cells, cost $C_{\\mathrm{dens}}$;",
        ha="center", va="bottom", fontsize=8, color="#666")
ax.text(X2 + STAGE_WIDTH / 2, Y_MAIN + 0.15, "sum-preserving resample to $(g_h, g_w)$",
        ha="center", va="bottom", fontsize=8, color="#666")

# --- STAGE 3: Tile Selection ---
add_arrow(ax, X2 + STAGE_WIDTH, Y_MAIN + 2.4, X3, Y_MAIN + 2.4)
add_module(ax, X3, Y_MAIN, "(3) Density-Aware\nTile Selection",
           "$s(T) \\geq \\tau$, dilate $d{=}2$, sparse explore", COLOR_SELECT,
           fs_title=10, fs_sub=8)
draw_tile_grid(ax, X3 + 0.4, Y_MAIN + 1.0, STAGE_WIDTH - 0.8, 1.2,
               [(1, 2), (1, 3), (2, 4), (2, 5)])
ax.text(X3 + STAGE_WIDTH / 2, Y_MAIN + 0.55,
        "tile sizes $\\{256, 384, 512\\}$ px\nselected $K \\leq N(I;t)$ tiles",
        ha="center", va="bottom", fontsize=8, color="#666")

# DAT contribution bracket around stages 2-3
add_bracket(ax, X2 - 0.2, Y_MAIN + STAGE_HEIGHT, X3 + STAGE_WIDTH + 0.2,
            "DAT Contribution", direction="up")

# --- STAGE 4: Tiled Detection ---
add_arrow(ax, X3 + STAGE_WIDTH, Y_MAIN + 2.4, X4, Y_MAIN + 2.4, "$K$ tiles")
add_module(ax, X4, Y_MAIN, "(4) Tiled Object Detection",
           "YOLOv8s default\n(refs: Faster R-CNN, RT-DETR)", COLOR_DETECT,
           fs_title=10.5, fs_sub=8)
# bypass: native-resolution crops from stage 1 straight to stage 4
ybypass = Y_MAIN - 0.55
ax.plot([X1 + STAGE_WIDTH / 2, X1 + STAGE_WIDTH / 2], [Y_MAIN, ybypass],
        color=COLOR_ARROW, lw=1.2)
ax.plot([X1 + STAGE_WIDTH / 2, X4 + STAGE_WIDTH / 2], [ybypass, ybypass],
        color=COLOR_ARROW, lw=1.2)
ax.plot([X4 + STAGE_WIDTH / 2, X4 + STAGE_WIDTH / 2], [ybypass, Y_MAIN],
        color=COLOR_ARROW, lw=1.2)
ax.add_patch(FancyArrow(X4 + STAGE_WIDTH / 2, ybypass, 0, Y_MAIN - ybypass - 0.05,
                        width=0.02, head_width=0.09, head_length=0.08,
                        length_includes_head=True, color=COLOR_ARROW, zorder=10))
ax.text((X1 + STAGE_WIDTH + X4) / 2, ybypass - 0.08, "native-resolution crops",
        ha="center", va="top", fontsize=8.5, color="#333")

ax.text(X4 + STAGE_WIDTH / 2, Y_MAIN + 1.3, "crop $\\to$ resize $640{\\times}640$ $\\to$ detect",
        ha="center", fontsize=8.5, color="#666")
ax.text(X4 + STAGE_WIDTH / 2, Y_MAIN + 0.9, "tile-local $\\to$ image coordinates",
        ha="center", va="center", fontsize=7.5, color="#666")
ax.text(X4 + STAGE_WIDTH / 2, Y_MAIN + 0.65, "same detector and weights as SAHI baseline",
        ha="center", va="center", fontsize=7.5, color="#666")

# --- STAGE 5: Boundary-Aware Merging ---
add_arrow(ax, X4 + STAGE_WIDTH, Y_MAIN + 2.4, X5, Y_MAIN + 2.4)
add_module(ax, X5, Y_MAIN, "(5) Boundary-Aware Merging", "", COLOR_MERGE,
           fs_title=10.5, fs_sub=8)
ax.text(X5 + STAGE_WIDTH / 2, Y_MAIN + 1.5,
        "1. collect per-tile boxes\n2. stitch seam-cut fragments\n3. class-wise NMS",
        ha="center", va="center", fontsize=8.5, color="#555")
ax.text(X5 + STAGE_WIDTH / 2, Y_MAIN + 0.4, "Final Object Detections", ha="center",
        va="bottom", fontsize=9.5, fontweight="bold")

# SAHI baseline bracket under stages 4-5
add_bracket(ax, X4 - 0.2, Y_MAIN - 0.05, X5 + STAGE_WIDTH + 0.2,
            "SAHI-based detection and merging", direction="down")

# --- BASELINE COMPARISON BAND ---
band = FancyBboxPatch((MARGIN_L, 1.2), FIG_W - 1.4, 1.5,
                      boxstyle="round,pad=0.05,rounding_size=0.1",
                      facecolor="#f7f7f7", edgecolor=COLOR_BASELINE, lw=1.0)
ax.add_patch(band)
ax.text(MARGIN_L + 0.2, 2.42, "Uniform Tiling Baseline (SAHI)", ha="left", va="top",
        fontsize=10.5, fontweight="bold", color="#777")
ax.text(MARGIN_L + 0.2, 1.95,
        "Input frame $\\to$ uniform grid $\\to$ detector on all "
        "$N(I;t)$ tiles $\\to$ boundary merging / NMS $\\to$ final detections",
        ha="left", va="center", fontsize=8.5, color="#666")
ax.text(MARGIN_L + 0.2, 1.55,
        "DAT replaces the uniform grid with density-selected tiles; "
        "the tiled detector and merging stages follow the SAHI workflow.",
        ha="left", va="center", fontsize=8.5, color="#666", style="italic")

# --- COST EQUATIONS PANEL (bottom-left of band, inset) ---
xc = FIG_W - 6.8
yc = 1.3
panel = FancyBboxPatch((xc, yc), 5.3, 1.35, boxstyle="round,pad=0.05,rounding_size=0.1",
                       facecolor="white", edgecolor="#999", lw=0.9)
ax.add_patch(panel)
ax.text(xc + 0.15, yc + 1.2, "Computational cost", ha="left", va="top", fontsize=9.5,
        fontweight="bold")
ax.text(xc + 0.15, yc + 0.85,
        r"$C_{\mathrm{uniform}} = N(I;t) \cdot C_{\mathrm{det}}$"
        "\n"
        r"$C_{\mathrm{DAT}} = C_{\mathrm{dens}} + K \cdot C_{\mathrm{det}},"
        r"\;\; K \leq N(I;t)$",
        ha="left", va="top", fontsize=9.5)
ax.text(xc + 0.15, yc + 0.22,
        "VisDrone val., t=256 px: E=37.2\\% empty tiles (objective: AP/AR within 1.0 pt)",
        ha="left", va="center", fontsize=7.5, color="#666")

fig.savefig("../images/pipeline.pdf", bbox_inches="tight", pad_inches=0.05)
fig.savefig("../images/pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
print("Saved images/pipeline.pdf and images/pipeline.png")
