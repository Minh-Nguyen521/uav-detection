import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "training"),
    str(ROOT / "training" / "scripts"),
    str(ROOT / "inference"),
]

from tqdm import tqdm  # noqa: E402

import _bootstrap as B  # noqa: E401  (sets up package paths)
from uavdet.adapters.visdrone import VisDroneDataset  # noqa: E402
from evaluate_tiling import load_detector_ultralytics  # noqa: E402

CONF = 0.25  # pseudo-GT bar: high-precision detections only
IMG_SIZE = 640
OUT_DIR = ROOT / "training/data/VisDrone2019-DET-train-y9e-pseudo"


def main(limit: int | None = None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    det = load_detector_ultralytics(
        ROOT / "training/models/public/dronefreak_visdrone_yolov9e.pt",
        "mps",
        IMG_SIZE,
        CONF,
        300,
        8,
    )
    ds = VisDroneDataset(ROOT / "training/data/VisDrone2019-DET-train")
    n = len(ds) if limit is None else min(limit, len(ds))
    total = 0
    for i in tqdm(range(n)):
        s = ds[i]
        r = det.predict_fn(s.image)
        boxes, scores, labels = r
        total += len(boxes)
        # VisDrone txt row: x,y,w,h, score(-1), trunc, occl, category.
        # parse_visdrone_annotation keeps categories 1..10 -> use 1.
        with open(
            OUT_DIR / (s.meta["file_name"].rsplit(".", 1)[0] + ".txt"), "w"
        ) as fh:
            for b in boxes:
                x, y, x2, y2 = b
                fh.write(f"{int(x)},{int(y)},{int(x2 - x)},{int(y2 - y)},-1,0,0,1\n")
    print(
        f"wrote {n} pseudo-annotation files, {total} boxes, {total / n:.1f}/image avg"
    )


if __name__ == "__main__":
    main()
