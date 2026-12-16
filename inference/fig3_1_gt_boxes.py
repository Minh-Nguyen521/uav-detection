#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "training" / "scripts"))
sys.path.insert(0, str(ROOT / "training"))

OUT = ROOT / "images" / "fig3_1_assets"

# same frame as the model-flow dump
IMG = ROOT / "training/data/VisDrone2019-DET-val/images/0000001_04527_d_0000008.jpg"
ANN = IMG.parents[1] / "annotations" / (IMG.stem + ".txt")
image = np.asarray(Image.open(IMG).convert("RGB"))
h, w = image.shape[:2]

# VisDrone GT: x,y,w,h,score(0),category,truncation,occlusion
gt = []
for line in ANN.read_text().splitlines():
    p = line.strip().split(",")
    if len(p) < 6 or p[5] in ("0", "11"):  # ignore regions / ignored
        continue
    x, y, bw, bh = int(p[0]), int(p[1]), int(p[2]), int(p[3])
    gt.append((x, y, x + bw, y + bh))
gt = np.array(gt, dtype=float)
print(f"image {w}x{h}, GT boxes: {len(gt)}")

# --- selected tiles: reuse the density-stage selection --------------------
import torch  # noqa: E402
from density_net import build_model, DensitySpec, predict_density_map  # noqa: E402
from uavdet.tiling.density import DATConfig, plan_from_density  # noqa: E402
from uavdet.types import Sample  # noqa: E402

mod_dir = ROOT / "training" / "models" / "tiny_in512_seed42"
ckpt = next(mod_dir.glob("density_*_best.pth"))
state = torch.load(ckpt, map_location="cpu", weights_only=True)
spec = DensitySpec(**state["spec"])
model = build_model(
    state["arch"], spec, objective=state.get("objective", "density"), pretrained=False
)
model.load_state_dict(state["model"])
model.eval()

CELL_PX, TILE = 32, 384
dmap = predict_density_map(
    model, image, spec, device="cpu", cell_px=CELL_PX, objective=state.get("objective", "density")
)
cfg = DATConfig(rel_thresh=0.05, tile_overlap=0.20, target_eff_px=16.0, input_size=TILE)
sample = Sample(image_id=0, image=image, boxes=np.zeros((0, 4)), labels=np.zeros(0, dtype=int))
plan = plan_from_density(sample, dmap, cfg)
tiles = list(plan.tiles)
print(f"selected tiles: {len(tiles)}")

# --- stage 4: GT boxes on selected tiles ------------------------------------
fig, ax = plt.subplots(figsize=(w / 100, h / 100))
ax.imshow(image)
for t in tiles:
    ax.add_patch(
        Rectangle((t.x1, t.y1), t.x2 - t.x1, t.y2 - t.y1, ec="cyan", fc="none", lw=0.8, alpha=0.6)
    )
for b in gt:
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], ec="#ffe600", fc="none", lw=1.0))
ax.axis("off")
fig.savefig(
    OUT / "stage4_gt_boxes_on_selected_tiles.png", dpi=150, bbox_inches="tight", pad_inches=0
)
plt.close(fig)

# --- stage 5: GT boxes on the whole frame (post-merge view) ------------------
fig, ax = plt.subplots(figsize=(w / 100, h / 100))
ax.imshow(image)
for b in gt:
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], ec="#00e676", fc="none", lw=1.2))
ax.axis("off")
fig.savefig(OUT / "stage5_gt_boxes_merged.png", dpi=150, bbox_inches="tight", pad_inches=0)
plt.close(fig)
print(
    f"outputs: {OUT / 'stage4_gt_boxes_on_selected_tiles.png'}, {OUT / 'stage5_gt_boxes_merged.png'}"
)
