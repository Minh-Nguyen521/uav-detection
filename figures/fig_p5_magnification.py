#!/usr/bin/env python3
"""P5: Object magnification by tiling (Section 2.2.1, Eq. 2.1).

Replaces the abstract grey-box schematic with a real VisDrone UAV frame.
Four standalone figures are produced (fig2_7a..d) so they can be inserted
either as four \\begin{figure} blocks or as \\subcaption subfigures:

  fig2_7a.pdf  native 1360x765 frame, target boxed, 256-px crop window
  fig2_7b.pdf  whole frame letterboxed to 640x640, stride-8 grid + inset
  fig2_7c.pdf  256-px tile resized 2.5x to 640x640, same stride-8 grid
  fig2_7d.pdf  presented object size by input configuration (bar chart)

The frame is a real, open VisDrone2019-DET validation image downloaded from
the official repository if not already present locally; the annotated target
(~22.8 px, the validation-set median) is located from its annotation file.
"""
from figstyle import setup_font, WIDTH, CM
setup_font()
import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from PIL import Image

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
CONFIG = {
    "OBJ": 22.8,                       # target linear size (validation median)
    "FRAME": (1360, 765),              # native frame resolution
    "INPUT": 640,                      # detector input size s
    "TILE": 256,                       # tile edge t for panels (b)-(c)
    "STRIDE": 8,                       # backbone stride at P3
    "COMPETENT": 32,                   # detector competent scale (px)
    "LOCAL_IMG": "../training/data/VisDrone2019-DET-val/images/"
                 "0000069_02480_d_0000007.jpg",
    "LOCAL_ANN": "../training/data/VisDrone2019-DET-val/annotations/"
                 "0000069_02480_d_0000007.txt",
    # Public open-access fallback (VisDrone sample hosted on HuggingFace)
    "URL": "https://huggingface.co/datasets/Ultralytics/VisDrone/resolve/"
           "main/images/val/0000069_02480_d_0000007.jpg",
    "CACHE": "/tmp/fig2_7_uav_frame.jpg",
}
obj, (FW, FH), inp = CONFIG["OBJ"], CONFIG["FRAME"], CONFIG["INPUT"]
stride, comp = CONFIG["STRIDE"], CONFIG["COMPETENT"]

# ----------------------------------------------------------------------
# 1. Obtain a real UAV frame (local copy preferred, else download)
# ----------------------------------------------------------------------
def fetch_frame():
    if os.path.exists(CONFIG["LOCAL_IMG"]):
        return Image.open(CONFIG["LOCAL_IMG"]).convert("RGB")
    if not os.path.exists(CONFIG["CACHE"]):
        os.makedirs(os.path.dirname(CONFIG["CACHE"]), exist_ok=True)
        req = urllib.request.Request(CONFIG["URL"],
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r, \
                open(CONFIG["CACHE"], "wb") as f:
            f.write(r.read())
    return Image.open(CONFIG["CACHE"]).convert("RGB")


img = fetch_frame()
if img.size != (FW, FH):
    img = img.resize((FW, FH), Image.LANCZOS)
img_arr = np.asarray(img)

# ----------------------------------------------------------------------
# 2. Locate the ~22.8-px target from the annotation file
# ----------------------------------------------------------------------
def find_target():
    if not os.path.exists(CONFIG["LOCAL_ANN"]):
        # deterministic fallback: a plausible road-side vehicle position
        return (1148, 191, 23, 16)
    best = None
    for line in open(CONFIG["LOCAL_ANN"]):
        parts = line.strip().split(",")
        if len(parts) < 8 or parts[4] == "0":
            continue
        x, y, w, h = (int(v) for v in parts[:4])
        side = max(w, h)
        if best is None or abs(side - obj) < abs(best[4] - obj):
            best = (x, y, w, h, side)
    x, y, w, h, _ = best
    return (x, y, w, h)


TX, TY, TW, TH = find_target()
TCX, TCY = TX + TW / 2, TY + TH / 2
# 256-px crop window centred on the target, clamped inside the frame
CX = int(min(max(TCX - CONFIG["TILE"] / 2, 0), FW - CONFIG["TILE"]))
CY = int(min(max(TCY - CONFIG["TILE"] / 2, 0), FH - CONFIG["TILE"]))
print(f"target bbox ({TX},{TY},{TW},{TH}); tile origin ({CX},{CY})")

# derived quantities (Eq. 2.1, o' = o * s / t)
scale_frame = inp / max(FW, FH)            # letterbox scale for whole frame
o_frame = obj * scale_frame
o_512 = obj * inp / 512
o_256 = obj * inp / CONFIG["TILE"]
o_128 = obj * inp / 128
print(f"letterbox {scale_frame:.3f}; frame {o_frame:.1f}px "
      f"({o_frame/stride:.1f} cells); 256-tile {o_256:.1f}px "
      f"({o_256/stride:.1f} cells)")


def stamp(ax, text, loc="upper left"):
    """Corner label on a semi-transparent white box."""
    xy = {"upper left": (0.015, 0.975, "left", "top"),
          "lower right": (0.985, 0.035, "right", "bottom"),
          "lower left": (0.015, 0.035, "left", "bottom")}[loc]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, fontsize=9,
            ha=xy[2], va=xy[3],
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.6",
                      alpha=0.9, lw=0.7))


def draw_grid(ax, size, spacing):
    for g in np.arange(0, size + 1, spacing):
        ax.axhline(g, color="cyan", lw=0.35, alpha=0.55)
        ax.axvline(g, color="cyan", lw=0.35, alpha=0.55)


# ----------------------------------------------------------------------
# 3. Panel (a): native frame
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * FH / FW))
ax.imshow(img_arr)
ax.add_patch(Rectangle((TX, TY), TW, TH, ec="#ff2d2d", lw=1.4, fc="none",
                       zorder=4))
ax.add_patch(Rectangle((CX, CY), CONFIG["TILE"], CONFIG["TILE"], ec="yellow",
                       lw=1.4, ls="--", fc="none", zorder=4))
ax.annotate("target", (TCX, TY), xytext=(TCX + 150, TY - 90), fontsize=9,
            color="white",
            bbox=dict(boxstyle="round,pad=0.3", fc="#ff2d2d", ec="none",
                      alpha=0.85),
            arrowprops=dict(arrowstyle="->", lw=1.0, color="#ff2d2d"),
            zorder=5)
stamp(ax, f"{FW} $\\times$ {FH} native frame (target: {obj} px)",
      loc="lower left")
ax.set_xlim(0, FW); ax.set_ylim(FH, 0); ax.axis("off")
fig.tight_layout()
fig.savefig("../images/fig2_7a.pdf")
fig.savefig("../images/fig2_7a.png", dpi=300)
plt.close(fig)

# ----------------------------------------------------------------------
# 4. Panel (b): whole frame letterboxed to 640x640
# ----------------------------------------------------------------------
lb_w, lb_h = FW * scale_frame, FH * scale_frame
pad_x, pad_y = (inp - lb_w) / 2, (inp - lb_h) / 2
lb_img = img.resize((round(lb_w), round(lb_h)), Image.LANCZOS)
canvas = Image.new("RGB", (inp, inp), (114, 114, 114))
canvas.paste(lb_img, (round(pad_x), round(pad_y)))
canvas_arr = np.asarray(canvas)

# target position inside the letterboxed canvas
bx = pad_x + TCX * scale_frame
by = pad_y + TCY * scale_frame

fig, ax = plt.subplots(figsize=(WIDTH * 0.62, WIDTH * 0.62))
ax.imshow(canvas_arr, extent=(0, inp, inp, 0))
draw_grid(ax, inp, stride * 4)                 # every 32 px for legibility
ax.add_patch(Rectangle((bx - o_frame / 2, by - o_frame / 2),
                       o_frame, o_frame, ec="#ff2d2d", lw=1.4, fc="none",
                       zorder=5))
stamp(ax, f"{o_frame:.1f} px ($\\sim${o_frame/stride:.1f} stride-8 cells)",
      loc="lower right")

# zoomed inset around the target
ins = ax.inset_axes([0.055, 0.09, 0.34, 0.34])
half = 26
ins.imshow(canvas_arr, extent=(0, inp, inp, 0))
ins.set_xlim(bx - half, bx + half); ins.set_ylim(by + half, by - half)
ins.add_patch(Rectangle((bx - o_frame / 2, by - o_frame / 2),
                        o_frame, o_frame, ec="#ff2d2d", lw=1.2, fc="none"))
ins.set_xticks([]); ins.set_yticks([])
for sp in ins.spines.values():
    sp.set_edgecolor("white"); sp.set_linewidth(1.2)
ax.indicate_inset_zoom(ins, edgecolor="white", alpha=0.9)
ax.set_xlim(0, inp); ax.set_ylim(inp, 0); ax.axis("off")
fig.tight_layout()
fig.savefig("../images/fig2_7b.pdf")
fig.savefig("../images/fig2_7b.png", dpi=300)
plt.close(fig)

# ----------------------------------------------------------------------
# 5. Panel (c): 256-px tile resized 2.5x to 640x640
# ----------------------------------------------------------------------
tile = img.crop((CX, CY, CX + CONFIG["TILE"], CY + CONFIG["TILE"]))
tile_up = tile.resize((inp, inp), Image.LANCZOS)
tile_arr = np.asarray(tile_up)
tile_scale = inp / CONFIG["TILE"]              # 2.5
# target centre inside the upscaled tile
tcx = (TCX - CX) * tile_scale
tcy = (TCY - CY) * tile_scale

fig, ax = plt.subplots(figsize=(WIDTH * 0.62, WIDTH * 0.62))
ax.imshow(tile_arr, extent=(0, inp, inp, 0))
draw_grid(ax, inp, stride * 4)                 # identical grid scale to (b)
ax.add_patch(Rectangle((tcx - o_256 / 2, tcy - o_256 / 2),
                       o_256, o_256, ec="#ff2d2d", lw=1.4, fc="none",
                       zorder=5))
stamp(ax, f"{CONFIG['TILE']}-px tile $\\rightarrow$ {inp}$\\times${inp} "
          f"input ({o_256:.1f} px, $\\sim${o_256/stride:.1f} cells)",
      loc="lower right")
ax.set_xlim(0, inp); ax.set_ylim(inp, 0); ax.axis("off")
fig.tight_layout()
fig.savefig("../images/fig2_7c.pdf")
fig.savefig("../images/fig2_7c.png", dpi=300)
plt.close(fig)

# ----------------------------------------------------------------------
# 6. Panel (d): presented object size by input configuration
# ----------------------------------------------------------------------
names = ["frame", "512 tile", "256 tile", "128 tile"]
vals = [o_frame, o_512, o_256, o_128]
fig, ax = plt.subplots(figsize=(WIDTH * 0.95, 8.5 * CM))
bars = ax.bar(names, vals, color="white", ec="black", width=0.62)
bars[2].set_hatch("//")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}",
            ha="center", fontsize=9)
ax.axhline(comp, color="grey", ls="--", lw=1.2)
ax.text(1.01, comp, f"Detector competent scale ({comp} px)",
        transform=ax.get_yaxis_transform(), ha="left", va="center",
        fontsize=9, color="grey")
from matplotlib.patches import Patch
ax.legend(handles=[
    Patch(facecolor="white", edgecolor="black", hatch="//",
          label="tile edge used in this thesis (256 px)"),
], loc="upper left", fontsize=8.5, frameon=False)
ax.set_ylabel("Object size at network (px)", fontsize=10)
ax.set_xlabel("Input configuration (tile edge $t$)", fontsize=10)
ax.set_ylim(0, 132)
ax.tick_params(labelsize=9)
ax.grid(True, axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("../images/fig2_7d.pdf")
fig.savefig("../images/fig2_7d.png", dpi=300)
plt.close(fig)

print("outputs: images/fig2_7a..d.pdf (+ .png)")
