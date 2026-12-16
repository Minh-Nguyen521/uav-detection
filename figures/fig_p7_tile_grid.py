#!/usr/bin/env python3
"""P7: Tile grid on a 1360x765 frame (Section 3.2.1)."""
from figstyle import setup_font, WIDTH, illustrative, CM
setup_font()
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

CONFIG = {"FRAME": (1360, 765), "TILE": 256, "OVERLAP": 0.2}
FW, FH = CONFIG["FRAME"]; T = CONFIG["TILE"]
stride = round(T * (1 - CONFIG["OVERLAP"]))

def starts(extent, t, s):
    xs = list(range(0, extent - t + 1, s))
    if xs[-1] + t < extent:
        xs.append(extent - t)
    return sorted(set(xs))

xs = starts(FW, T, stride)
ys = starts(FH, T, stride)
assert xs == [0, 205, 410, 615, 820, 1025, 1104], xs
assert ys == [0, 205, 410, 509], ys
n = len(xs) * len(ys)
assert n == 28, n
print("columns:", xs)
print("rows:", ys)
print("tiles:", n, "stride:", stride, "overlap:", T - stride)

fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * (FH + 260) / FW))
ax.set_xlim(-30, FW + 30); ax.set_ylim(FH + 220, -90)
ax.set_aspect("equal"); ax.axis("off")
ax.add_patch(Rectangle((0, 0), FW, FH, ec="black", fc="white", lw=1.2))
for j, y0 in enumerate(ys):
    for i, x0 in enumerate(xs):
        hatch = "//" if (i + j) % 2 == 0 else "\\\\"
        ax.add_patch(Rectangle((x0, y0), min(T, FW-x0), min(T, FH-y0),
                               ec="black", fc="none", lw=0.5, hatch=hatch, alpha=0.5))
# overlap band between first two columns
ax.add_patch(Rectangle((stride, 0), T - stride, FH, fc="grey", alpha=0.2, ec="none"))

# t: tile size arrow close to frame, label above the arrow
ax.annotate("", xy=(0, -40), xytext=(T, -40),
            arrowprops=dict(arrowstyle="<->", lw=0.9))
ax.text(T/2, -40, "tile size $t$ = 256 px", ha="center", va="bottom", fontsize=9)

# stride arrow close to frame, label further above
ax.annotate("", xy=(0, FH + 40), xytext=(stride, FH + 40),
            arrowprops=dict(arrowstyle="<->", lw=0.9))
ax.text(stride/2, FH + 110, "stride $s_t$ = 205 px", ha="center", va="bottom", fontsize=9)

fig.savefig("../images/tile_grid.pdf")
fig.savefig("../images/tile_grid.png", dpi=300)
print("outputs: images/tile_grid.pdf images/tile_grid.png")
