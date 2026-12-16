#!/usr/bin/env python3
"""P4a: IoU vs box offset (Section 2.1.5) and P4b: IoU schematic (Section 2.5.1).

Layout fixes: callout text moved to empty whitespace (lower right), arrows
rerouted to avoid crossing curves, one-axis/both-axes distinguished by
legend placement and marker clarity, all fonts 9-10 pt to match body text.
"""
from figstyle import setup_font, WIDTH, CM
setup_font()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

# ---------- P4a ----------
d = np.linspace(0, 10, 801)
fig, ax = plt.subplots(figsize=(WIDTH * 1.06, 9.5 * CM))

# Box sizes = quartiles of the VisDrone min-side distribution (val split,
# 38,759 annotated objects): Q25=10, Q50=18, Q75=29, Q95=63 px.
sizes = [10, 18, 29, 63]
colors = ["#e74c3c", "#e67e22", "#2ecc71", "#3498db"]
markers = ["o", "s", "^", "D"]
MK_EVERY = 800 // 5     # ~5 markers per curve: crisp, uncrowded


def iou_one_axis(s, d):
    """IoU for two aligned squares of side s, shifted d along one axis."""
    inter = np.maximum(0.0, s - d) * s
    union = s * s + s * d
    return np.where(union > 0, inter / union, 0.0)


def iou_both_axes(s, d):
    """IoU for two aligned squares of side s, shifted d along both axes."""
    side = np.maximum(0.0, s - d)
    inter = side * side
    union = 2.0 * s * s - inter
    return np.where(union > 0, inter / union, 0.0)


# one-axis curves: solid; both-axes curves: dashed; colour encodes box size
for s, c in zip(sizes, colors):
    ax.plot(d, iou_one_axis(s, d), color=c, linestyle="-", lw=1.8,
            label=f"$s = {s}$")
    ax.plot(d, iou_both_axes(s, d), color=c, linestyle="--", lw=1.4,
            alpha=0.9)

# threshold guides
ax.axhline(0.50, color="grey", linestyle=":", lw=1)
ax.text(0.15, 0.505, "AP50 (IoU 0.50)", fontsize=9, color="grey", va="bottom")
ax.axhline(0.75, color="grey", linestyle=":", lw=1)
ax.text(0.15, 0.755, "AP75 (IoU 0.75)", fontsize=9, color="grey", va="bottom")

# marked point: s = 18 (median of VisDrone min-side), d = 3 px
s = 18; dd = 3
iou1 = float(iou_one_axis(s, dd))
iou2 = float(iou_both_axes(s, dd))
assert round(iou1, 3) == 0.714, iou1
assert round(iou2, 3) == 0.532, iou2
# sanity: both curves monotonically non-increasing over the plotted range
for s_ in sizes:
    a = iou_one_axis(s_, d); b = iou_both_axes(s_, d)
    assert np.all(np.diff(a) <= 1e-12), f"one-axis not monotone for s={s_}"
    assert np.all(np.diff(b) <= 1e-12), f"both-axes not monotone for s={s_}"
    assert np.all(b <= a + 1e-12), f"both-axes above one-axis for s={s_}"
ax.plot(dd, iou1, "o", color=colors[0], ms=7, zorder=5)
ax.plot(dd, iou2, "o", color=colors[0], ms=7, zorder=5)

# callout box in empty lower-right whitespace, arrow curved away from curves
callout = ("$s = 18$ (median), $d = 3$:\n"
           "one axis: 0.714\n"
           "both axes: 0.532")
ax.annotate(callout, xy=(dd, iou2), xytext=(0.76, 0.16),
            textcoords="axes fraction", fontsize=9, va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="grey", lw=0.8),
            arrowprops=dict(arrowstyle="->", lw=0.9, color="black",
                            connectionstyle="arc3,rad=-0.25",
                            relpos=(0.0, 0.65)))

ax.set_xlabel("Shift $d$ (px)", fontsize=10)
ax.set_ylabel("IoU", fontsize=10)
ax.tick_params(labelsize=9)
ax.set_xlim(0, 10.2); ax.set_ylim(0, 1.02)
ax.grid(True, alpha=0.25)

# legend: colour encodes box size; line style encodes shift type
handles = [Line2D([0], [0], color=c, lw=1.8, ls="-",
                  label=f"$s = {s}$") for s, c in zip(sizes, colors)]
handles += [
    Line2D([0], [0], color="black", lw=1.8, ls="-", label="shift one axis"),
    Line2D([0], [0], color="black", lw=1.4, ls="--", label="shift both axes"),
]
ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.95,
          ncol=3, columnspacing=1.2, handlelength=2.4, borderpad=0.5)

fig.tight_layout()
fig.savefig("../images/iou_vs_offset.pdf")
fig.savefig("../images/iou_vs_offset.png", dpi=300)
plt.close(fig)

# ---------- P4b ----------
# IoU schematic (Figure 2.18): one definition panel + three examples.
# Layout rules: no text inside the box geometry, badges well below the boxes,
# expanded ylim so shifted boxes are never clipped, single top-level legend,
# 13 pt Times New Roman to match the CTU thesis template.
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 13,
})


def iou(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    ix = max(0, min(ax0+aw, bx0+bw) - max(ax0, bx0))
    iy = max(0, min(ay0+ah, by0+bh) - max(ay0, by0))
    inter = ix * iy
    return inter / (aw*ah + bw*bh - inter)


def inter_rect(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    ix0 = max(ax0, bx0); iy0 = max(ay0, by0)
    ix1 = min(ax0+aw, bx0+bw); iy1 = min(ay0+ah, by0+bh)
    return (ix0, iy0, max(0, ix1-ix0), max(0, iy1-iy0))


# ---- geometry -----------------------------------------------------------
BW, BH = 64, 48                      # box size (data units)
GTX, GTY = 10, 10                    # ground-truth origin
GT = (GTX, GTY, BW, BH)
AREA = BW * BH


def shift_for(target, dx):
    """Vertical shift dy so the diagonal shift (dx, dy) hits the target IoU.

    With equal-size boxes displaced by (dx, dy), the intersection is
    (BW-dx)*(BH-dy); solve inter/(2*AREA-inter) = target for dy.
    """
    inter = 2 * AREA * target / (1 + target)
    dy = BH - inter / (BW - dx)
    return dy


# diagonal displacements (right AND up): exact 0.80 / 0.50 / 0.20
EX_SHIFTS = [(6, shift_for(0.80, 6)),
             (12, shift_for(0.50, 12)),
             (20, shift_for(0.20, 20))]

# canvas: generous margin above the highest shifted box, below the badges
DY_MAX = max(dy for _, dy in EX_SHIFTS)
TOP = GTX + DY_MAX + BH + 14
BOT = -46
fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 9.2 * CM))
for k, ax in enumerate(axes):
    ax.set_xlim(GTX - 8, GTX + BW + 30)
    ax.set_ylim(BOT, TOP)
    ax.set_aspect("equal")
    ax.axis("off")

    if k == 0:
        # definition panel: near-aligned boxes, formula badge below
        dx, dy = 4, 3
    else:
        dx, dy = EX_SHIFTS[k - 1]
    pr = (GTX + dx, GTY + dy, BW, BH)

    # ground truth: solid green; prediction: dashed blue, shifted diagonally
    ax.add_patch(Rectangle(GT[:2], BW, BH, ec="#2e7d32", fc="none", lw=2.2))
    ax.add_patch(Rectangle(pr[:2], BW, BH, ec="#1565c0", fc="none", lw=1.8,
                           linestyle="--"))
    # hatched intersection region in every panel
    ir = inter_rect(GT, pr)
    if ir[2] > 0 and ir[3] > 0:
        ax.add_patch(Rectangle(ir[:2], ir[2], ir[3], fc="grey", ec="none",
                               alpha=0.35, hatch="//", zorder=1))

    # badge: standalone whitespace below the boxes, generous padding
    if k == 0:
        txt = ("IoU($B_p$, $B_g$)\n"
               "= $|B_p \\cap B_g|$\n"
               "/ $|B_p \\cup B_g|$")
    else:
        txt = f"IoU = {iou(GT, pr):.2f}"
    ax.text((2 * GTX + BW) / 2 + dx / 2, BOT + 14, txt, fontsize=13,
            ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="0.5",
                      lw=0.8))

# single horizontal legend at the top of the figure
handles = [Patch(facecolor="none", edgecolor="#2e7d32", lw=2.2,
                 label="Ground-truth box $B_g$"),
           Patch(facecolor="none", edgecolor="#1565c0", lw=1.8,
                 linestyle="--", label="Predicted box $B_p$"),
           Patch(facecolor="grey", edgecolor="none", alpha=0.35,
                 hatch="//", label="Intersection $|B_p \\cap B_g|$")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
           fontsize=13, handlelength=1.8, columnspacing=1.4,
           bbox_to_anchor=(0.5, 0.99))
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig("../images/iou_schematic.pdf")
fig.savefig("../images/iou_schematic.png", dpi=300)
for dx, dy in EX_SHIFTS:
    print(f"dx={dx:.2f} dy={dy:.2f} ->",
          f"IoU = {iou(GT, (GTX + dx, GTY + dy, BW, BH)):.4f}")
print("outputs written")
