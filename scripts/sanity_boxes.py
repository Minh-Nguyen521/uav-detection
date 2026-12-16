import sys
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
from uavdet.geometry import iou_matrix
from uavdet.tiling.merge import MergeConfig, merge_detections, tag_edge_flags
from uavdet.types import Detections
from evaluate_tiling import build_density_policies, load_detector_ultralytics

OUT = ROOT / "training" / "results"


def main():
    det = load_detector_ultralytics(
        ROOT / "training/models/yolov8/best.pt", "mps", 640, 0.05, 300, 8
    )
    pols, _ = build_density_policies(
        {},
        ROOT / "training/models/shufflenet_density_in512_seed42/"
        "density_shufflenet_density_in512_seed42_best.pth",
        "mps",
        CostModel(),
        640,
    )
    policy = [x for x in pols if x.name.startswith("DATnet-balanced")][0]
    mcfg = MergeConfig()

    ds = VisDroneDataset(ROOT / "training/data/VisDrone2019-DET-test-dev")
    for idx in [0, 10, 100]:
        s = ds[idx]
        tiles, flags, extra = policy.plan(s, det)
        per_tile = det.detect_batch(s, tiles, input_size=extra["inputs"][0])
        parts = []
        for i, (tile, d) in enumerate(zip(tiles, per_tile)):
            parts.append(
                Detections(
                    boxes=d.boxes.copy(),
                    scores=d.scores.copy(),
                    labels=d.labels.copy(),
                    tile_ids=np.full(len(d), i),
                    edge_flags=tag_edge_flags(
                        d, tile, s.width, s.height, mcfg.edge_margin_px
                    ),
                )
            )
        merged = merge_detections(Detections.concat(parts), mcfg)

        gt, ign = s.boxes, s.meta["ignore_boxes"]
        pb, ps = merged.boxes, merged.scores
        print(
            f"\n=== img {idx} ({s.meta['file_name']}) "
            f"{s.width}x{s.height}: {len(tiles)} tiles, "
            f"{len(gt)} GT, {len(pb)} pred, {len(ign)} ignore"
        )

        if len(gt) and len(pb):
            best = iou_matrix(gt, pb).max(axis=1)
            m = (best >= 0.5).sum()
            print(
                f"  GT matched@0.5: {m}/{len(gt)} "
                f"({m / len(gt):.0%})  median best-IoU {np.median(best):.3f}"
            )
        if len(ign) and len(pb):
            in_ign = (iou_matrix(pb, ign) > 0.3).sum()
            print(f"  preds overlapping ignore: {in_ign}/{len(pb)}")
        if len(pb):
            print(
                f"  pred score range: {ps.min():.3f}..{ps.max():.3f}, "
                f"median size {np.median((pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])):.0f}px²"
            )
        if len(gt):
            print(
                f"  GT size range: "
                f"{np.prod((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).min():.0f}-"
                f"{np.median(np.prod((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]), axis=0)):.0f} px²"
            )

        fig, ax = plt.subplots(figsize=(14, 8))
        ax.imshow(s.image)
        for b in gt:
            ax.add_patch(
                plt.Rectangle(
                    (b[0], b[1]),
                    b[2] - b[0],
                    b[3] - b[1],
                    fill=False,
                    ec="lime",
                    lw=1.5,
                )
            )
        for b in pb[ps > 0.15]:
            ax.add_patch(
                plt.Rectangle(
                    (b[0], b[1]),
                    b[2] - b[0],
                    b[3] - b[1],
                    fill=False,
                    ec="red",
                    lw=0.8,
                    alpha=0.7,
                )
            )
        ax.set_title(f"img {idx}: green=GT, red=pred(score>0.15), {len(tiles)} tiles")
        fig.savefig(OUT / f"sanity_img{idx}.png", dpi=110, bbox_inches="tight")
        print(f"  saved sanity_img{idx}.png")


if __name__ == "__main__":
    main()
