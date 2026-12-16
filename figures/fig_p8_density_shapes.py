#!/usr/bin/env python3
"""P8: Tensor shapes through the density branch (Section 3.3.1).

Uses the real VisDrone validation frame 0000069_00483_d_0000002.jpg
(the same frame as fig:empty-tiles-frame): ground-truth splats are
computed from the annotations, shown anamorphically squashed in the
512x512 input, and resampled back onto the frame cell grid.
"""
from figstyle import setup_font, CM
setup_font()
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

IMG = "../training/data/VisDrone2019-DET-val/images/0000069_00483_d_0000002.jpg"
ANN = ("../training/data/VisDrone2019-DET-val/annotations/"
       "0000069_00483_d_0000002.txt")
FW, FH = 1360, 765
IN = 512
C = 32
NS = 16
g_w, g_h = math.ceil(FW / C), math.ceil(FH / C)   # 43 x 24
g_small = IN // NS                                  # 32

# --- ground truth from the real annotation ----------------------------
objs = []
for line in open(ANN):
    p = line.strip().split(",")
    if len(p) < 8:
        continue
    x, y, w, h = (int(v) for v in p[:4])
    cat = int(p[5])
    if cat in (0, 11):
        continue
    objs.append((x, y, w, h))
pts = np.array([[x + w / 2, y + h / 2] for (x, y, w, h) in objs])
print("objects:", len(pts))

img = np.asarray(Image.open(IMG).convert("RGB"))
assert img.shape[:2] == (FH, FW)
img_sq = np.asarray(Image.fromarray(img).resize((IN, IN), Image.BILINEAR))

def gaussian_stack(P, gw, gh, sigma_cells):
    gx = np.arange(gw); gy = np.arange(gh)
    D = np.zeros((gh, gw))
    norm = 1.0 / (2 * np.pi * sigma_cells ** 2)
    for cx, cy in P:
        fx = np.exp(-0.5 * ((gx - cx) / sigma_cells) ** 2)
        fy = np.exp(-0.5 * ((gy - cy) / sigma_cells) ** 2)
        D += norm * np.outer(fy, fx)
    return D

# splats in 512-input cells (centres scaled into 32x32 grid)
pts_sq_cells = np.column_stack([pts[:, 0] / FW * g_small, pts[:, 1] / FH * g_small])
D_sq = gaussian_stack(pts_sq_cells, g_small, g_small, sigma_cells=1.0)

# sum-preserving resample back to the 43x24 frame grid
gy_f = (np.arange(g_h) + 0.5) / g_h * g_small - 0.5
gx_f = (np.arange(g_w) + 0.5) / g_w * g_small - 0.5
gy_f = np.clip(gy_f, 0, g_small - 1); gx_f = np.clip(gx_f, 0, g_small - 1)
y0i = np.floor(gy_f).astype(int); x0i = np.floor(gx_f).astype(int)
y1i = np.minimum(y0i + 1, g_small - 1); x1i = np.minimum(x0i + 1, g_small - 1)
wy = gy_f - y0i; wx = gx_f - x0i
D_frame = (
    D_sq[y0i][:, x0i] * (1 - wy)[:, None] * (1 - wx)[None, :]
    + D_sq[y0i][:, x1i] * (1 - wy)[:, None] * wx[None, :]
    + D_sq[y1i][:, x0i] * wy[:, None] * (1 - wx)[None, :]
    + D_sq[y1i][:, x1i] * wy[:, None] * wx[None, :]
)
D_frame *= D_sq.sum() / D_frame.sum()

# --- layout -----------------------------------------------------------
FIG_W = 15 * CM
HF = 20.0
SC = HF / FH
WF = FW * SC
SQ = IN * SC
XMAX = 2 * WF + SQ + 16.5 + 20.5 + 4
fig, ax = plt.subplots(figsize=(FIG_W, FIG_W * 31.5 / XMAX))
ax.set_xlim(0, XMAX); ax.set_ylim(-1.5, 30); ax.axis("off")
ax.set_aspect("equal")
Y0 = 5.0

def frame_rect(x):
    return Rectangle((x, Y0), WF, HF, ec="black", fc="none", lw=1.2)

def overlay_grid(x, y, w, h, nx, ny):
    for i in range(1, nx):
        xx = x + w * i / nx
        ax.plot([xx, xx], [y, y + h], color="grey", lw=0.35, alpha=0.6,
                zorder=3)
    for j in range(1, ny):
        yy = y + h * j / ny
        ax.plot([x, x + w], [yy, yy], color="grey", lw=0.35, alpha=0.6,
                zorder=3)

# ---------------- panel 1: the real frame ------------------------------
XF = 2
ax.imshow(img, extent=(XF, XF + WF, Y0 + HF, Y0), origin="upper",
          aspect="auto", interpolation="bilinear", zorder=1)
ax.add_patch(frame_rect(XF))
overlay_grid(XF, Y0, WF, HF, g_w, g_h)
ax.text(XF + WF / 2, Y0 - 1.3, f"frame ${FW}\\times{FH}$",
        ha="center", va="top", fontsize=9)
ax.text(XF + WF / 2, Y0 - 4.6, f"${g_w}\\times{g_h}$ (cell = {C} px)",
        ha="center", va="top", fontsize=7.5, color="grey")

# ---------------- arrow 1: resize -------------------------------------
XB = XF + WF + 3.5
XC = XB + 13
ax.annotate("", xy=(XC, Y0 + HF / 2), xytext=(XB, Y0 + HF / 2),
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color="black"))
ax.text((XB + XC) / 2, Y0 + HF / 2 + 1.2, "resize", ha="center",
        va="bottom", fontsize=8.5)
ax.text((XB + XC) / 2, Y0 + HF / 2 - 1.2, "aspect ratio\nnot preserved",
        ha="center", va="top", fontsize=7, color="grey")

# ---------------- panel 2: squashed input with splats ------------------
XS, YS = XC, Y0 + (HF - SQ) / 2
ax.imshow(img_sq, extent=(XS, XS + SQ, YS + SQ, YS), origin="upper",
          aspect="auto", interpolation="bilinear", zorder=1)
ax.imshow(D_sq, cmap="YlOrRd", extent=(XS, XS + SQ, YS + SQ, YS),
          origin="upper", aspect="auto", interpolation="nearest",
          alpha=0.55, vmin=0, vmax=D_sq.max(), zorder=2)
ax.add_patch(Rectangle((XS, YS), SQ, SQ, ec="black", fc="none", lw=1.2))
overlay_grid(XS, YS, SQ, SQ, g_small, g_small)
ax.text(XC + SQ / 2, YS - 1.3, f"input ${IN}\\times{IN}$",
        ha="center", va="top", fontsize=9)
ax.text(XC + SQ / 2, YS - 4.6, f"${g_small}\\times{g_small}$: "
        f"$\\tilde{{D}}$, $G_s$ (stride {NS})",
        ha="center", va="top", fontsize=7.5, color="grey")

# ---------------- arrow 2: resample -----------------------------------
XD = XC + SQ + 3.5
XE = XD + 17
ax.annotate("", xy=(XE, Y0 + HF / 2), xytext=(XD, Y0 + HF / 2),
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color="black"))
ax.text((XD + XE) / 2, Y0 + HF / 2 + 1.2, "resample", ha="center",
        va="bottom", fontsize=8.5)
ax.text((XD + XE) / 2, Y0 + HF / 2 - 1.2,
        "$\\tilde{D}$: sum-preserving\n$G_s$: interpolated",
        ha="center", va="top", fontsize=7, color="grey")

# ---------------- panel 3: prediction on the frame cell grid -----------
XF2 = XE
ax.imshow(D_frame, cmap="YlOrRd", extent=(XF2, XF2 + WF, Y0 + HF, Y0),
          origin="upper", aspect="auto", interpolation="nearest",
          vmin=0, vmax=D_sq.max(), zorder=1)
ax.add_patch(frame_rect(XF2))
overlay_grid(XF2, Y0, WF, HF, g_w, g_h)
ax.text(XF2 + WF / 2, Y0 - 1.3, f"prediction $\\tilde{{D}}$ (${g_w}\\times{g_h})$",
        ha="center", va="top", fontsize=9)
ax.text(XF2 + WF / 2, Y0 - 4.6, "integral of $\\tilde{D}$ "
        "over a region\nestimates its object count",
        ha="center", va="top", fontsize=7.5, color="grey")

fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02)
fig.savefig("../images/density_shapes.pdf")
fig.savefig("../images/density_shapes.png", dpi=300)
print("outputs: images/density_shapes.pdf images/density_shapes.png")
