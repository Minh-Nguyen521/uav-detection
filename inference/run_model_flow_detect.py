#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

TRAINING = Path(__file__).resolve().parents[1] / "training"
sys.path.insert(0, str(TRAINING / "scripts"))
sys.path.insert(0, str(TRAINING))

from density_net import build_model, DensitySpec, predict_density_map  # noqa: E402
from uavdet.tiling.density import DATConfig, plan_from_density  # noqa: E402
from uavdet.tiling.merge import MergeConfig, merge_detections, tag_edge_flags  # noqa: E402
from uavdet.types import Detections, Sample  # noqa: E402


def save_fig(fig_fn, path):
    fig = fig_fn()
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tiny_in512_seed42")
    ap.add_argument("--image", default=None)
    ap.add_argument(
        "--yolo",
        default="yolov8/best.pt",
        help="YOLO checkpoint relative to training/models/",
    )
    ap.add_argument(
        "--out",
        default="/Users/minh/Code/Project/NienLuan/ChuyenNganh/images/model_flow",
    )
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # --- image ----------------------------------------------------------
    if args.image:
        img_path = Path(args.image)
    else:
        img_path = sorted(
            (TRAINING / "data" / "VisDrone2019-DET-val" / "images").glob("*.jpg")
        )[3]
    image = np.asarray(Image.open(img_path).convert("RGB"))
    h, w = image.shape[:2]
    print(f"image: {img_path.name} ({w}x{h})")

    # --- density net -> DensityMap ---------------------------------------
    mod_dir = TRAINING / "models" / args.run
    ckpt = next(mod_dir.glob("density_*_best.pth"))
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    spec = DensitySpec(**state["spec"])
    model = build_model(
        state["arch"],
        spec,
        objective=state.get("objective", "density"),
        pretrained=False,
    )
    model.load_state_dict(state["model"])
    model.eval()

    class DS:
        image_id = 0

    CELL_PX = 32
    TILE = 384

    dmap = predict_density_map(
        model,
        image,
        spec,
        device="cpu",
        cell_px=CELL_PX,
        objective=state.get("objective", "density"),
    )
    print(f"density map: {dmap.density.shape}, sum={dmap.density.sum():.1f}")

    # --- tile selection (DAT plan) --------------------------------------
    cfg = DATConfig(
        rel_thresh=0.05, tile_overlap=0.20, target_eff_px=16.0, input_size=TILE
    )
    sample = Sample(
        image_id=0, image=image, boxes=np.zeros((0, 4)), labels=np.zeros(0, dtype=int)
    )
    plan = plan_from_density(sample, dmap, cfg)
    tiles = list(plan.tiles)
    print(f"selected tiles: {len(tiles)}")

    tile_dir = out / "tiles"
    tile_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    ax.imshow(image)
    for t in tiles:
        ax.add_patch(
            Rectangle(
                (t.x1, t.y1), t.x2 - t.x1, t.y2 - t.y1, ec="cyan", fc="none", lw=1.2
            )
        )
    ax.axis("off")
    fig.savefig(
        tile_dir / "selected_tiles.png", dpi=150, bbox_inches="tight", pad_inches=0
    )
    plt.close(fig)

    # --- YOLO detection on selected tiles --------------------------------
    from ultralytics import YOLO

    yolo = YOLO(str(TRAINING / "models" / args.yolo))
    INPUT_SZ = 640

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
        # ultralytics maps predictions back to input-array coordinates already
        xyxy[:, [0, 2]] += t.x1
        xyxy[:, [1, 3]] += t.y1
        det = Detections(boxes=xyxy, scores=conf, labels=cls)
        det.tile_ids = np.full(len(det), ti, dtype=int)
        det.edge_flags = tag_edge_flags(det, t, w, h, margin=2.0)
        parts.append(det)
    raw = Detections(
        boxes=np.vstack([p.boxes for p in parts]),
        scores=np.concatenate([p.scores for p in parts]),
        labels=np.concatenate([p.labels for p in parts]),
    )
    raw.tile_ids = np.concatenate([p.tile_ids for p in parts])
    raw.edge_flags = np.vstack([p.edge_flags for p in parts])
    print(f"raw detections: {len(raw)}")

    det_dir = out / "detect"
    det_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    ax.imshow(image)
    for t in tiles:
        ax.add_patch(
            Rectangle(
                (t.x1, t.y1),
                t.x2 - t.x1,
                t.y2 - t.y1,
                ec="cyan",
                fc="none",
                lw=0.8,
                alpha=0.6,
            )
        )
    for b in raw.boxes:
        ax.add_patch(
            Rectangle(
                (b[0], b[1]), b[2] - b[0], b[3] - b[1], ec="#ffe600", fc="none", lw=1.0
            )
        )
    ax.axis("off")
    fig.savefig(
        det_dir / "raw_detections.png", dpi=150, bbox_inches="tight", pad_inches=0
    )
    plt.close(fig)

    # --- merge -----------------------------------------------------------
    merged = merge_detections(
        raw, MergeConfig(strategy="boundary_aware", iou_thresh=0.5, score_thresh=0.05)
    )
    print(f"merged detections: {len(merged)}")

    merge_dir = out / "merge"
    merge_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    ax.imshow(image)
    for b in merged.boxes:
        ax.add_patch(
            Rectangle(
                (b[0], b[1]), b[2] - b[0], b[3] - b[1], ec="#00e676", fc="none", lw=1.2
            )
        )
    ax.axis("off")
    fig.savefig(
        merge_dir / "merged_detections.png", dpi=150, bbox_inches="tight", pad_inches=0
    )
    plt.close(fig)

    print(f"saved to {out}")


if __name__ == "__main__":
    main()
