"""Demo the full DAT pipeline end-to-end on one or more frames.

Steps shown on screen (PNG saved alongside the input):
  1. density net (ShuffleNet) -> density grid D~, scale grid Gs
  2. tile selection (tau* from the run's report + dilation)
  3. YOLOv8s per selected tile (native-resolution crops)
  4. boundary-aware merge -> final boxes

Usage:
  python scripts/demo_dat.py [indices...]        # default: first 3 val frames
  python scripts/demo_dat.py 0 10 100            # specific frames
"""

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "training"),
    str(ROOT / "training" / "scripts"),
    str(ROOT / "inference"),
]

import _bootstrap as B  # noqa: F401
from uavdet.adapters.visdrone import VisDroneDataset
from uavdet.cost import CostModel
from uavdet.tiling.merge import MergeConfig, merge_detections
from evaluate_tiling import build_density_policies, load_detector_ultralytics

DETECTOR_CKPT = ROOT / "training/models/yolov8/best.pt"
DENSITY_CKPT = (
    ROOT / "training/models/shufflenet_density_in512_seed42/"
    "density_shufflenet_density_in512_seed42_best.pth"
)
OUT = ROOT / "training" / "results"


def run_frame(idx, det, policy, ds, merge_cfg):
    s = ds[idx]
    img = np.asarray(s.image)

    t0 = time.perf_counter()
    tiles, flags, extra = policy.plan(s, det)
    t1 = time.perf_counter()
    dmaps = extra.get("dat_plan", {})  # may hold grid maps

    per_tile = det.detect_batch(s, tiles, input_size=extra["inputs"][0])
    parts = []
    for i, (tile, d) in enumerate(zip(tiles, per_tile)):
        parts.append(d)
    t2 = time.perf_counter()
    raw = Detections.concat(parts) if parts else Detections.empty()
    merged = merge_detections(raw, merge_cfg)
    t3 = time.perf_counter()

    return {
        "sample": s,
        "image": img,
        "tiles": tiles,
        "raw": raw,
        "merged": merged,
        "t_plan": t1 - t0,
        "t_detect": t2 - t1,
        "t_merge": t3 - t2,
        "grid": extra.get("precomputed"),
        "dmaps": dmaps,
    }


def annotate(ax, boxes, scores, labels, edgecolor):
    for b, sc, lb in zip(boxes, scores, labels):
        x1, y1, x2, y2 = b
        ax.add_patch(
            plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=edgecolor, lw=1.0)
        )
        ax.text(x1, y1 - 2, f"{sc:.2f}", fontsize=4, color=edgecolor)


def make_figure(res, idx):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    img = res["image"]
    h, w = img.shape[:2]

    # Panel 1: density-guided tile selection
    axes[0].imshow(img)
    for t in res["tiles"]:
        rect = plt.Rectangle(
            (t.x1, t.y1), t.x2 - t.x1, t.y2 - t.y1, fill=False, ec="lime", lw=0.8
        )
        axes[0].add_patch(rect)
    # ground truth in blue
    for b in res["sample"].boxes:
        axes[0].add_patch(
            plt.Rectangle(
                (b[0], b[1]),
                b[2] - b[0],
                b[3] - b[1],
                fill=False,
                ec="deepskyblue",
                lw=0.6,
            )
        )
    axes[0].set_title(
        f"frame {idx}: {len(res['tiles'])} tiles selected "
        f"(GT: {len(res['sample'].boxes)} objs, blue)"
    )

    # Panel 2: per-tile raw detections (before merge)
    axes[1].imshow(img)
    annotate(axes[1], res["raw"].boxes, res["raw"].scores, res["raw"].labels, "red")
    axes[1].set_title(f"raw per-tile detections: {len(res['raw'].boxes)}")

    # Panel 3: after boundary-aware merge
    axes[2].imshow(img)
    annotate(
        axes[2],
        res["merged"].boxes,
        res["merged"].scores,
        res["merged"].labels,
        "yellow",
    )
    axes[2].set_title(f"after merge: {len(res['merged'].boxes)} detections")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    return fig


def main():
    idxs = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    device = "mps"
    print(f"[demo] loading YOLOv8s ({DETECTOR_CKPT.name}) on {device}")
    det = load_detector_ultralytics(DETECTOR_CKPT, device, 640, 0.05, 300, 8)
    print("[demo] loading density net (ShuffleNet)")
    pols, _ = build_density_policies({}, DENSITY_CKPT, device, CostModel(), 640)
    policy = [p for p in pols if p.name.startswith("DATnet-balanced")][0]
    merge_cfg = MergeConfig()
    ds = VisDroneDataset(ROOT / "training/data/VisDrone2019-DET-val")

    OUT.mkdir(parents=True, exist_ok=True)
    for idx in idxs:
        res = run_frame(idx, det, policy, ds, merge_cfg)
        fig = make_figure(res, idx)
        out = OUT / f"demo_frame{idx:04d}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(
            f"[demo] frame {idx}: tiles={len(res['tiles'])} "
            f"raw={len(res['raw'].boxes)} merged={len(res['merged'].boxes)} | "
            f"plan {res['t_plan'] * 1e3:.0f}ms detect {res['t_detect'] * 1e3:.0f}ms "
            f"merge {res['t_merge'] * 1e3:.0f}ms -> {out}"
        )


if __name__ == "__main__":
    main()
