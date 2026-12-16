from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["VISDRONE_CLASSES", "parse_visdrone_annotation",
           "visdrone_to_coco", "VisDroneDataset"]

VISDRONE_CLASSES = {
    1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor",
}
VISDRONE_IGNORE_CATEGORIES = {0, 11}


@dataclass
class VisDroneObject:
    box_xyxy: tuple[float, float, float, float]
    category: int
    ignored: bool
    truncation: int
    occlusion: int


def parse_visdrone_annotation(path: str | os.PathLike) -> list[VisDroneObject]:
    objs: list[VisDroneObject] = []
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip().rstrip(",")
            if not line:
                continue
            parts = [p for p in line.split(",") if p != ""]
            if len(parts) < 6:
                continue
            x, y, w, h = (float(parts[0]), float(parts[1]),
                          float(parts[2]), float(parts[3]))
            score = int(float(parts[4]))
            cat = int(float(parts[5]))
            trunc = int(float(parts[6])) if len(parts) > 6 else 0
            occ = int(float(parts[7])) if len(parts) > 7 else 0
            ignored = (score == 0) or (cat in VISDRONE_IGNORE_CATEGORIES)
            objs.append(VisDroneObject(
                box_xyxy=(x, y, x + w, y + h), category=cat, ignored=ignored,
                truncation=trunc, occlusion=occ))
    return objs


def visdrone_to_coco(root: str | os.PathLike, out_json: str | os.PathLike,
                     image_dir: str = "images",
                     ann_dir: str = "annotations",
                     keep_ignored_as_crowd: bool = True) -> dict:
    """Convert a VisDrone-DET split to COCO JSON; ignore regions become ``iscrowd=1``."""
    from PIL import Image  # local import: adapters should not force the dep

    root = Path(root)
    images, annotations = [], []
    ann_id = 1
    img_paths = sorted(
        p for p in (root / image_dir).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    for img_id, p in enumerate(img_paths, start=1):
        with Image.open(p) as im:
            w, h = im.size
        images.append({"id": img_id, "file_name": p.name,
                       "width": w, "height": h})
        ann_path = root / ann_dir / (p.stem + ".txt")
        if not ann_path.exists():
            continue
        for o in parse_visdrone_annotation(ann_path):
            if o.ignored and not keep_ignored_as_crowd:
                continue
            x1, y1, x2, y2 = o.box_xyxy
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                # COCO category ids kept identical to VisDrone ids (1..10)
                "category_id": o.category,
                "bbox": [x1, y1, bw, bh],
                "area": bw * bh,
                "iscrowd": 1 if o.ignored else 0,
                "visdrone_truncation": o.truncation,
                "visdrone_occlusion": o.occlusion,
            })
            ann_id += 1

    coco = {
        "info": {"description": "VisDrone-DET converted by uavdet"},
        "images": images,
        "annotations": annotations,
        "categories": [{"id": k, "name": v}
                       for k, v in sorted(VISDRONE_CLASSES.items())],
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(coco, fh)
    return coco


class VisDroneDataset:
    """Yields :class:`~uavdet.types.Sample`; ignore regions in ``meta['ignore_boxes']``."""

    def __init__(self, root, image_dir="images", ann_dir="annotations",
                 classes=None):
        from PIL import Image  # noqa: F401  (import check, used in __getitem__)
        self.root = Path(root)
        self.image_dir = image_dir
        self.ann_dir = ann_dir
        self.classes = classes or sorted(VISDRONE_CLASSES)
        self.paths = sorted(
            p for p in (self.root / image_dir).iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        from ..types import Sample

        p = self.paths[i]
        image = np.asarray(Image.open(p).convert("RGB"))
        ann_path = self.root / self.ann_dir / (p.stem + ".txt")
        boxes, labels, ignore = [], [], []
        if ann_path.exists():
            for o in parse_visdrone_annotation(ann_path):
                if o.ignored:
                    ignore.append(o.box_xyxy)
                elif o.category in self.classes:
                    boxes.append(o.box_xyxy)
                    labels.append(self.classes.index(o.category))
        return Sample(
            image_id=i,
            image=image,
            boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
            labels=np.asarray(labels, dtype=int),
            meta={"ignore_boxes": np.asarray(ignore).reshape(-1, 4),
                  "file_name": p.name, "source": "visdrone"},
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]
