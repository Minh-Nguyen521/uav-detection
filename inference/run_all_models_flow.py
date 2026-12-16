#!/usr/bin/env python3
import sys
from pathlib import Path
import shutil

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING / "scripts"))
sys.path.insert(0, str(TRAINING))

from density_net import build_model, DensitySpec, predict_density_map
from uavdet.tiling.density import DATConfig, plan_from_density
from uavdet.tiling.merge import MergeConfig, merge_detections, tag_edge_flags
from uavdet.types import Detections, Sample

# --- Config -------------------------------------------------------------
OUT_ROOT = Path(__file__).resolve().parents[1] / "images" / "model_flow_all"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

IMG_PATH = sorted((TRAINING / "data" / "VisDrone2019-DET-val" / "images").glob("*.jpg"))[3]
image = np.asarray(Image.open(IMG_PATH).convert("RGB"))
H, W = image.shape[:2]
sample = Sample(image_id=0, image=image, boxes=np.zeros((0, 4)), labels=np.zeros(0, dtype=int))

YOLO_CKPT = TRAINING / "models" / "yolov8" / "best.pt"
INPUT_SZ = 640
TILE_SIZE = 384
CELL_PX = 32

from ultralytics import YOLO

yolo = YOLO(str(YOLO_CKPT))


def save_stage(fig_fn, path):
    fig = fig_fn()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# --- Find all density models --------------------------------------------
models = []
for run_dir in TRAINING.glob("models/*"):
    if not run_dir.is_dir():
        continue
    ckpt = next(run_dir.glob("density_*_best.pth"), None)
    if ckpt:
        models.append((run_dir.name, ckpt))

print(f"Found {len(models)} density models:")
for name, _ in models:
    print(f"  - {name}")

# --- Run each model -----------------------------------------------------
for model_name, ckpt_path in models:
    out_dir = OUT_ROOT / model_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir()

    print(f"\n=== Running {model_name} ===")

    # Load model
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    spec = DensitySpec(**state["spec"])
    model = build_model(
        state["arch"], spec, objective=state.get("objective", "density"), pretrained=False
    )
    model.load_state_dict(state["model"])
    model.eval()

    # 1. Density map
    dmap = predict_density_map(
        model,
        image,
        spec,
        device="cpu",
        cell_px=CELL_PX,
        objective=state.get("objective", "density"),
    )
    print(f"  density map: {dmap.density.shape}, sum={dmap.density.sum():.1f}")

    # Save density grid
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(dmap.density, cmap="viridis")
    ax.set_title(f"Density Map ({dmap.density.shape[0]}x{dmap.density.shape[1]})")
    ax.axis("off")
    save_stage(lambda: fig, out_dir / "density_grid.png")

    # 2. Tile selection
    cfg = DATConfig(rel_thresh=0.05, tile_overlap=0.20, target_eff_px=16.0, input_size=TILE_SIZE)
    plan = plan_from_density(sample, dmap, cfg)
    tiles = list(plan.tiles)
    print(f"  selected tiles: {len(tiles)}")

    # Save tiles
    fig, ax = plt.subplots(figsize=(W / 100, H / 100))
    ax.imshow(image)
    for t in tiles:
        ax.add_patch(
            Rectangle((t.x1, t.y1), t.x2 - t.x1, t.y2 - t.y1, ec="cyan", fc="none", lw=1.0)
        )
    ax.set_title(f"Selected Tiles ({len(tiles)})")
    ax.axis("off")
    save_stage(lambda: fig, out_dir / "selected_tiles.png")

    # 3. YOLO detection
    parts = []
    for ti, t in enumerate(tiles):
        crop = image[t.y1 : t.y2, t.x1 : t.x2]
        if crop.size == 0:
            continue
        res = yolo(crop, imgsz=INPUT_SZ, verbose=False)
        xb = res[0].boxes
        if len(xb) == 0:
            continue
        xyxy = xb.xyxy.cpu().numpy()
        conf = xb.conf.cpu().numpy()
        cls = xb.cls.cpu().numpy().astype(int)
        sx, sy = crop.shape[1] / INPUT_SZ, crop.shape[0] / INPUT_SZ
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]] * sx + t.x1
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]] * sy + t.y1
        det = Detections(boxes=xyxy, scores=conf, labels=cls)
        det.tile_ids = np.full(len(det), ti, dtype=int)
        det.edge_flags = tag_edge_flags(det, t, W, H, margin=2.0)
        parts.append(det)

    if not parts:
        raw = Detections(boxes=np.zeros((0, 4)), scores=np.zeros(0), labels=np.zeros(0, dtype=int))
    else:
        raw = Detections(
            boxes=np.vstack([p.boxes for p in parts]),
            scores=np.concatenate([p.scores for p in parts]),
            labels=np.concatenate([p.labels for p in parts]),
        )
        raw.tile_ids = np.concatenate([p.tile_ids for p in parts])
        raw.edge_flags = np.vstack([p.edge_flags for p in parts])
    print(f"  raw detections: {len(raw)}")

    # Save raw detections
    fig, ax = plt.subplots(figsize=(W / 100, H / 100))
    ax.imshow(image)
    for b in raw.boxes:
        ax.add_patch(
            Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], ec="#ffe600", fc="none", lw=1.0)
        )
    ax.set_title(f"Raw Detections ({len(raw)})")
    ax.axis("off")
    save_stage(lambda: fig, out_dir / "raw_detections.png")

    # 4. Merge
    merged = merge_detections(
        raw, MergeConfig(strategy="boundary_aware", iou_thresh=0.5, score_thresh=0.05)
    )
    print(f"  merged detections: {len(merged)}")

    # Save merged
    fig, ax = plt.subplots(figsize=(W / 100, H / 100))
    ax.imshow(image)
    for b in merged.boxes:
        ax.add_patch(
            Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], ec="#00e676", fc="none", lw=1.2)
        )
    ax.set_title(f"Merged Detections ({len(merged)})")
    ax.axis("off")
    save_stage(lambda: fig, out_dir / "merged_detections.png")

    print(f"  Saved to {out_dir}")

print("\nDone. All outputs in:", OUT_ROOT)
