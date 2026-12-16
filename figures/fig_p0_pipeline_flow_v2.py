#!/usr/bin/env python3
"""
Ghép 13 hình ảnh thực tế của các giai đoạn thành sơ đồ luồng 5 giai đoạn (DAT Pipeline Flow).
Xuất ra cả định dạng vector PDF (cho LaTeX) và PNG (300 DPI).
"""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})

# Bảng màu đồng bộ với phong cách sơ đồ học thuật (Forest Green & Pastel)
STROKE_GREEN = "#23783c"
STROKE_RED   = "#b85450"
STROKE_SLATE = "#2f3542"

FILL_STAGE1  = "#f4f9f5"
FILL_STAGE2  = "#fcf4f9"
FILL_STAGE3  = "#fff9ec"
FILL_STAGE45 = "#f2f7fc"


def load_img(img_dir: Path, filename: str) -> np.ndarray:
    p = img_dir / filename
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {p}")
    return np.asarray(Image.open(p).convert("RGB"))


def place_image(fig, img_arr: np.ndarray, rect: list[float],
                title: str = "", subtitle: str = "",
                border_color: str = STROKE_GREEN, lw: float = 1.4,
                title_fs: float = 9.0, sub_fs: float = 8.0):
    """Đặt một bức ảnh vào vị trí [left, bottom, width, height] trên canvas."""
    ax = fig.add_axes(rect)
    ax.imshow(img_arr)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(border_color)
        spine.set_linewidth(lw)
    if title:
        ax.set_title(title, fontsize=title_fs, fontweight="bold",
                     color="#1e272e", pad=4)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=sub_fs, color="#3c5a46", labelpad=4)
    return ax


def draw_group_box(ax_bg, x, y, w, h, header_text: str,
                   fill_color: str, edge_color: str = STROKE_GREEN,
                   badge_text: str = ""):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.015",
        facecolor=fill_color, edgecolor=edge_color,
        linewidth=1.8, zorder=1
    )
    ax_bg.add_patch(box)
    ax_bg.text(x + 0.012, y + h - 0.018, header_text,
               ha="left", va="top", fontsize=11, fontweight="bold",
               color=edge_color, zorder=3)
    if badge_text:
        ax_bg.text(x + w - 0.012, y + h - 0.018, badge_text,
                   ha="right", va="top", fontsize=9.5, style="italic",
                   color="#444444", zorder=3)


def draw_arrow(ax_bg, p1: tuple[float, float], p2: tuple[float, float],
               label: str = "", color: str = STROKE_GREEN,
               rad: float = 0.0, lw: float = 1.8, label_offset=(0.0, 0.014)):
    conn = f"arc3,rad={rad}"
    arr = FancyArrowPatch(
        p1, p2, connectionstyle=conn,
        arrowstyle="-|>,head_width=5.5,head_length=7.0",
        color=color, lw=lw, zorder=10
    )
    ax_bg.add_patch(arr)
    if label:
        mx = (p1[0] + p2[0]) / 2 + label_offset[0]
        my = (p1[1] + p2[1]) / 2 + label_offset[1]
        ax_bg.text(mx, my, label, ha="center", va="center",
                   fontsize=8.5, fontweight="bold", color=color,
                   bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                             edgecolor=color, lw=0.8),
                   zorder=12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", type=Path, default=Path("."),
                    help="Thư mục chứa 13 file ảnh stage1..stage5")
    ap.add_argument("--out", type=Path, default=Path("pipeline_visual_flow"),
                    help="Tên file xuất ra (không kèm đuôi .pdf/.png)")
    args = ap.parse_args()

    d = args.img_dir

    # Nạp đủ 13 hình ảnh
    im_s1_native = load_img(d, "stage1_input_frame.png")
    im_s1_512    = load_img(d, "stage1_input_resized_512.png")

    im_stem0     = load_img(d, "stage2_layer_stem_0_mean.png")
    im_stem1     = load_img(d, "stage2_layer_stem_1_mean.png")
    im_stem2     = load_img(d, "stage2_layer_stem_2_mean.png")
    im_stem3     = load_img(d, "stage2_layer_stem_3_mean.png")
    im_neck0     = load_img(d, "stage2_layer_neck_0_mean.png")
    im_neck1     = load_img(d, "stage2_layer_neck_1_mean.png")
    im_head      = load_img(d, "stage2_layer_head_mean.png")
    im_dgrid     = load_img(d, "stage2_density_grid.png")

    im_s3_tiles  = load_img(d, "stage3_selected_tiles.png")
    im_s4_det    = load_img(d, "stage4_gt_boxes_on_selected_tiles.png")
    im_s5_merge  = load_img(d, "stage5_gt_boxes_merged.png")

    fig = plt.figure(figsize=(18, 9.2), dpi=300)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    # =========================================================================
    # HÀNG 1: STAGE (1) INPUT NORMALISATION & STAGE (2) DENSITY ESTIMATION
    # =========================================================================
    draw_group_box(
        ax_bg, 0.015, 0.53, 0.255, 0.44,
        "(1) Input Normalisation",
        fill_color=FILL_STAGE1, edge_color=STROKE_GREEN,
        badge_text="Dual-branch split"
    )
    place_image(
        fig, im_s1_native, [0.025, 0.62, 0.125, 0.24],
        title="Input Frame $I$",
        subtitle="Native $W{\\times}H$ ($1360{\\times}765$)"
    )
    place_image(
        fig, im_s1_512, [0.165, 0.62, 0.092, 0.24],
        title="Anisotropic Resize",
        subtitle="$512{\\times}512$ square"
    )
    draw_arrow(ax_bg, (0.151, 0.74), (0.164, 0.74))

    # Stage (2) Container: Tiny CNN Internal Layers -> Resampled Density Grid
    draw_group_box(
        ax_bg, 0.295, 0.53, 0.690, 0.44,
        "(2) Density Estimation (Tiny CNN Forward Pass, Cost $C_{\\mathrm{dens}} \\approx 0.17$ GFLOPs)",
        fill_color=FILL_STAGE2, edge_color=STROKE_GREEN,
        badge_text="Thesis Contribution (Part 1)"
    )

    draw_arrow(ax_bg, (0.258, 0.74), (0.306, 0.74), label="$512^2$", label_offset=(0, 0.025))

    # 7 lớp nội bộ của Tiny CNN
    cnn_layers = [
        (im_stem0, "Stem 1", "$16{\\times}256^2$\n($s{=}2$, 480p)"),
        (im_stem1, "Stem 2", "$16{\\times}128^2$\n($s{=}2$, 2,352p)"),
        (im_stem2, "Stem 3", "$16{\\times}64^2$\n($s{=}2$, 2,352p)"),
        (im_stem3, "Stem 4", "$16{\\times}32^2$\n($s{=}2$, 2,352p)"),
        (im_neck0, "Refine 1", "$16{\\times}32^2$\n($s{=}1$, 2,352p)"),
        (im_neck1, "Refine 2", "$16{\\times}32^2$\n($s{=}1$, 2,352p)"),
        (im_head,  "1×1 Head", "$2{\\times}32^2$\n($s{=}1$, 34p)"),
    ]
    x_start = 0.308
    w_layer = 0.062
    h_layer = 0.21
    y_layer = 0.635
    gap_layer = 0.012

    for idx, (im_l, t_l, sub_l) in enumerate(cnn_layers):
        xl = x_start + idx * (w_layer + gap_layer)
        place_image(fig, im_l, [xl, y_layer, w_layer, h_layer],
                    title=t_l, subtitle=sub_l, title_fs=8.5, sub_fs=7.2)
        if idx < len(cnn_layers) - 1:
            draw_arrow(ax_bg,
                       (xl + w_layer + 0.001, y_layer + h_layer / 2),
                       (xl + w_layer + gap_layer - 0.001, y_layer + h_layer / 2),
                       lw=1.3)

    # Ngoặc gộp 3x Stem và 2x Refine bên dưới các lớp CNN
    x_s2 = x_start + 1 * (w_layer + gap_layer)
    x_s4 = x_start + 3 * (w_layer + gap_layer) + w_layer
    ax_bg.plot([x_s2, x_s2, x_s4, x_s4], [0.565, 0.553, 0.553, 0.565], color=STROKE_GREEN, lw=1.3)
    ax_bg.text((x_s2 + x_s4) / 2, 0.548, "$\\mathbf{\\times 3}$ Stride-2 Stem Blocks",
               ha="center", va="top", fontsize=8.0, fontweight="bold", color=STROKE_GREEN)

    x_r1 = x_start + 4 * (w_layer + gap_layer)
    x_r2 = x_start + 5 * (w_layer + gap_layer) + w_layer
    ax_bg.plot([x_r1, x_r1, x_r2, x_r2], [0.565, 0.553, 0.553, 0.565], color=STROKE_GREEN, lw=1.3)
    ax_bg.text((x_r1 + x_r2) / 2, 0.548, "$\\mathbf{\\times 2}$ Stride-1 Refine",
               ha="center", va="top", fontsize=8.0, fontweight="bold", color=STROKE_GREEN)

    # Bản đồ mật độ đã lấy mẫu lại về lưới ảnh gốc (g_h, g_w)
    x_head_end = x_start + 6 * (w_layer + gap_layer) + w_layer
    x_dgrid = 0.840
    draw_arrow(ax_bg, (x_head_end + 0.002, y_layer + h_layer / 2),
               (x_dgrid - 0.002, y_layer + h_layer / 2),
               label="resample", label_offset=(0, 0.032), lw=1.5)

    place_image(
        fig, im_dgrid, [x_dgrid, 0.62, 0.132, 0.24],
        title="Coarse Grid $\\tilde{D}, G_s$",
        subtitle="Sum-preserving resample to $(g_h, g_w)$\n(32-px cells; $\\sum \\tilde{D} =$ object count)"
    )

    # =========================================================================
    # HÀNG 2: STAGE (3) SELECTION -> STAGE (4) DETECTION -> STAGE (5) MERGING
    # =========================================================================
    # Stage (3) Container
    draw_group_box(
        ax_bg, 0.085, 0.03, 0.280, 0.43,
        "(3) Tile Selection Policy",
        fill_color=FILL_STAGE3, edge_color=STROKE_GREEN,
        badge_text="Thesis Contribution (Part 2)"
    )
    place_image(
        fig, im_s3_tiles, [0.105, 0.115, 0.240, 0.265],
        title="Selected $K \\leq N(I; t)$ Tiles",
        subtitle="Score $s(T) = \\sum_{(i,j)\\in T} \\tilde{D}[i,j] \\geq \\tau$  |  Dilate $d{=}2$ cells\n"
                 "Optional sparse explore  |  Size $\\{256, 384, 512\\}$ px via $G_s$"
    )

    # Mũi tên truyền \tilde{D}, G_s từ cuối Stage (2) xuống đầu Stage (3)
    ax_bg.plot([x_dgrid + 0.066, x_dgrid + 0.066, 0.225, 0.225],
               [0.56, 0.495, 0.495, 0.462],
               color=STROKE_GREEN, lw=1.8, ls="-", zorder=9)
    draw_arrow(ax_bg, (0.225, 0.475), (0.225, 0.460), color=STROKE_GREEN)
    ax_bg.text(0.56, 0.503,
               "Coarse grids $\\tilde{D}$ (expected count) and $G_s$ (mean object size in px)",
               ha="center", va="bottom", fontsize=9.0, fontweight="bold",
               color=STROKE_GREEN,
               bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=STROKE_GREEN, lw=0.9),
               zorder=12)

    # Stages (4) & (5) Container (SAHI Baseline)
    draw_group_box(
        ax_bg, 0.395, 0.03, 0.590, 0.43,
        "SAHI Baseline Workflow (Unchanged Detector, Weights, and Boundary-Aware Merging)",
        fill_color=FILL_STAGE45, edge_color=STROKE_SLATE,
        badge_text="Cost: $K \\cdot C_{\\mathrm{det}}$"
    )

    # Stage (4) Image
    place_image(
        fig, im_s4_det, [0.415, 0.115, 0.240, 0.265],
        title="(4) Tiled Detection (YOLOv8s @ 640 px)",
        subtitle="Crop $K$ native tiles $\\rightarrow$ resize 640 $\\rightarrow$ infer (refs: Faster R-CNN, RT-DETR)\n"
                 "Map tile-local $\\rightarrow$ image coords & flag internal seam-cut edges",
        border_color=STROKE_SLATE
    )

    # Stage (5) Image
    place_image(
        fig, im_s5_merge, [0.720, 0.115, 0.240, 0.265],
        title="(5) Boundary-Aware Merging",
        subtitle="1. Pool per-tile boxes   2. Stitch seam-cut fragments across seams\n"
                 "3. Standard per-class NMS $\\rightarrow$ Final Merged Detections",
        border_color=STROKE_SLATE
    )

    # Mũi tên từ Stage (3) sang Stage (4)
    draw_arrow(ax_bg, (0.366, 0.25), (0.412, 0.25),
               label="$K$ tiles", color=STROKE_GREEN, label_offset=(0, 0.03))

    # Mũi tên từ Stage (4) sang Stage (5)
    draw_arrow(ax_bg, (0.658, 0.25), (0.717, 0.25),
               label="pooled boxes\n+ seam flags", color=STROKE_SLATE, label_offset=(0, 0.038))

    # =========================================================================
    # ĐƯỜNG BYPASS ĐỘ PHÂN GIẢI GỐC: STAGE (1) -> STAGE (4)
    # =========================================================================
    x_native_out = 0.045
    y_native_out = 0.53
    y_bypass_bot = 0.008
    x_stage4_in  = 0.535

    ax_bg.plot(
        [x_native_out, x_native_out, x_stage4_in, x_stage4_in],
        [y_native_out, y_bypass_bot, y_bypass_bot, 0.03],
        color=STROKE_RED, lw=2.0, ls="--", zorder=11
    )
    draw_arrow(ax_bg, (x_stage4_in, 0.015), (x_stage4_in, 0.032), color=STROKE_RED, lw=2.0)
    ax_bg.text(
        0.29, y_bypass_bot + 0.006,
        "Native-resolution frame ($1360{\\times}765$) preserved for un-resampled pixel cropping",
        ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=STROKE_RED,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff5f5", edgecolor=STROKE_RED, lw=1.0),
        zorder=12
    )

    out_pdf = args.out.with_suffix(".pdf")
    out_png = args.out.with_suffix(".png")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    print(f"Đã xuất thành công: {out_pdf} và {out_png}")


if __name__ == "__main__":
    main()
