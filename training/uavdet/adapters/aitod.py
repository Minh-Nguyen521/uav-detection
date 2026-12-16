from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

__all__ = ["AITOD_CLASSES", "AITOD_SIZE_BINS", "AITODDataset",
           "coco_json_to_samples", "summarise_coco"]

AITOD_CLASSES = {
    1: "airplane", 2: "bridge", 3: "storage-tank", 4: "ship",
    5: "swimming-pool", 6: "vehicle", 7: "person", 8: "wind-mill",
}

#: AI-TOD size bins on sqrt(area), in pixels.
AITOD_SIZE_BINS = {
    "very_tiny": (2.0, 8.0),
    "tiny": (8.0, 16.0),
    "small": (16.0, 32.0),
    "medium": (32.0, 64.0),
}


class AITODDataset:
    """COCO-JSON backed dataset yielding :class:`~uavdet.types.Sample`."""

    def __init__(self, ann_file, image_root, class_map: dict | None = None,
                 skip_crowd: bool = True):
        self.ann_file = Path(ann_file)
        self.image_root = Path(image_root)
        with open(self.ann_file) as fh:
            self.coco = json.load(fh)
        self.images = sorted(self.coco["images"], key=lambda im: im["id"])
        self.by_image = defaultdict(list)
        for a in self.coco["annotations"]:
            self.by_image[a["image_id"]].append(a)
        cats = sorted(c["id"] for c in self.coco.get("categories", []))
        self.class_ids = cats or sorted(AITOD_CLASSES)
        self.class_map = class_map or {c: i for i, c in
                                       enumerate(self.class_ids)}
        self.skip_crowd = skip_crowd

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        from PIL import Image

        from ..types import Sample

        im = self.images[i]
        path = self.image_root / im["file_name"]
        image = np.asarray(Image.open(path).convert("RGB"))
        boxes, labels, ignore = [], [], []
        for a in self.by_image[im["id"]]:
            x, y, w, h = a["bbox"]
            box = (x, y, x + w, y + h)
            if a.get("iscrowd", 0) and self.skip_crowd:
                ignore.append(box)
                continue
            boxes.append(box)
            labels.append(self.class_map.get(a["category_id"], 0))
        return Sample(
            image_id=int(im["id"]),
            image=image,
            boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
            labels=np.asarray(labels, dtype=int),
            meta={"ignore_boxes": np.asarray(ignore).reshape(-1, 4),
                  "file_name": im["file_name"], "source": "coco"},
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def coco_json_to_samples(ann_file, image_root, **kw):
    return AITODDataset(ann_file, image_root, **kw)


def summarise_coco(ann_file) -> dict:
    """Sanity-check a converted dataset: counts and the size histogram."""
    with open(ann_file) as fh:
        coco = json.load(fh)
    anns = [a for a in coco["annotations"] if not a.get("iscrowd", 0)]
    sizes = np.array([np.sqrt(max(a["bbox"][2], 0) * max(a["bbox"][3], 0))
                      for a in anns])
    bins = {name: int(((sizes >= lo) & (sizes < hi)).sum())
            for name, (lo, hi) in AITOD_SIZE_BINS.items()}
    bins["large(>=64)"] = int((sizes >= 64).sum())
    return {
        "n_images": len(coco["images"]),
        "n_instances": len(anns),
        "n_ignored": len(coco["annotations"]) - len(anns),
        "mean_object_size_px": float(sizes.mean()) if len(sizes) else 0.0,
        "median_object_size_px": float(np.median(sizes)) if len(sizes) else 0.0,
        "frac_under_16px": float((sizes < 16).mean()) if len(sizes) else 0.0,
        "size_bins": bins,
        "n_categories": len(coco.get("categories", [])),
    }
