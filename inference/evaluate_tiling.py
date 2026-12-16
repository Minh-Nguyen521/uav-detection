#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

# FP16 inference: ~free on MPS/GPU tensor cores, negligible AP change.
_HALF_PRECISION = (
    False  # passed via quantize= (half= is deprecated in ultralytics>=8.4)
)

import sys as _sys

_sys.path.insert(
    0,
    str(
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "training"
        / "scripts"
    ),
)
import sys
import _bootstrap as B

B.require("torch", "pip install torch")
B.require("PIL", "pip install pillow")

import torch  # noqa: E402

from uavdet.adapters.visdrone import VisDroneDataset  # noqa: E402


# UAVDT object_category -> YOLO class index used throughout this thesis
# (VisDrone order: pedestrian0 people1 bicycle2 car3 van4 truck5 tricycle6
#  awning-tricycle7 bus8 motor9). UAVDT annotates vehicles only.
UAVDT_TO_YOLO = {1: 3, 2: 5, 3: 8}
# UAVDT-native executors trained on {car,truck,bus} only (0-based)
UAVDT_TO_NATIVE = {1: 0, 2: 1, 3: 2}


class UAVDTDataset:
    """Yields Samples from a UAVDT benchmark-M dump (strided, capped)."""

    def __init__(
        self,
        seq_root: Path,
        gt_root: Path,
        stride: int = 25,
        max_sequences: int | None = None,
        class_map: dict | None = None,
    ):
        from PIL import Image  # noqa: F401  (checked in __getitem__)

        self.seq_root = Path(seq_root)
        self.gt_root = Path(gt_root)
        # class_map: UAVDT category -> detector class index; defaults to
        # the VisDrone-label convention used by the thesis's executors
        self.class_map = class_map if class_map is not None else UAVDT_TO_YOLO
        seqs = sorted(p.name for p in self.seq_root.iterdir() if p.is_dir())
        if max_sequences:
            seqs = seqs[:max_sequences]
        self.entries: list[tuple[str, str]] = []  # (seq, frame_filename)
        for s in seqs:
            gt = self.gt_root / f"{s}_gt.txt"
            if not gt.exists():
                continue  # test split has no public GT
            frames = sorted(p.name for p in (self.seq_root / s).glob("*.jpg"))
            for f in frames[::stride]:
                self.entries.append((s, f))

    def __len__(self):
        return len(self.entries)

    def _load_gt(self, seq: str, frame_no: int):
        boxes, labels = [], []
        for fname, cat in ((f"{seq}_gt.txt", False), (f"{seq}_gt_whole.txt", False)):
            path = self.gt_root / fname
            if not path.exists():
                continue
            seen = set()
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split(",")
                    if len(parts) < 8 or int(parts[0]) != frame_no:
                        continue
                    obj = parts[1]
                    if obj in seen:
                        continue
                    seen.add(obj)
                    x, y, w, h = map(float, parts[2:6])
                    c = int(parts[7])
                    if c not in self.class_map or w <= 0 or h <= 0:
                        continue
                    boxes.append((x, y, x + w, y + h))
                    labels.append(self.class_map[c])
        return boxes, labels

    def _load_ignore(self, seq: str, frame_no: int):
        path = self.gt_root / f"{seq}_gt_ignore.txt"
        if not path.exists():
            return []
        out = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) < 6 or int(parts[0]) != frame_no:
                    continue
                x, y, w, h = map(float, parts[2:6])
                if w > 0 and h > 0:
                    out.append((x, y, x + w, y + h))
        return out

    def __getitem__(self, i):
        from PIL import Image

        from uavdet.types import Sample

        seq, fname = self.entries[i]
        frame_no = int(fname[3:9])
        image = np.asarray(Image.open(self.seq_root / seq / fname).convert("RGB"))
        boxes, labels = self._load_gt(seq, frame_no)
        ignore = self._load_ignore(seq, frame_no)
        return Sample(
            image_id=i,
            image=image,
            boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
            labels=np.asarray(labels, dtype=int),
            meta={
                "ignore_boxes": np.asarray(ignore).reshape(-1, 4),
                "file_name": f"{seq}/{fname}",
                "source": "uavdt",
                "sequence": seq,
            },
        )


from uavdet.cost import CostModel  # noqa: E402
from uavdet.types import Sample, Tile  # noqa: E402
from uavdet.detector import Detector  # noqa: E402
from uavdet.detector import TorchDetectorAdapter  # noqa: E402
from uavdet.pipeline import (
    DATPolicy,
    FullFramePolicy,  # noqa: E402
    Policy,
    UniformPolicy,
    run_policy,
)
from uavdet.tiling.density import DATConfig, plan_from_density  # noqa: E402
from uavdet.tiling.uniform import UniformTilingConfig, plan_uniform  # noqa: E402
from uavdet.tiling.merge import MergeConfig  # noqa: E402
from uavdet.tiling.uniform import UniformTilingConfig  # noqa: E402


def _is_ultralytics(ckpt_path: Path) -> bool:
    """Tell an Ultralytics checkpoint from a torchvision one, without loading the model twice."""
    try:
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except Exception:
        return True  # Ultralytics pickles can refuse a plain torch.load
    if not isinstance(blob, dict):
        return True
    if blob.get("arch") in {"fasterrcnn", "retinanet", "fcos"}:
        return False
    return (
        "train_args" in blob or "ema" in blob or not isinstance(blob.get("model"), dict)
    )


def load_detector_ultralytics(
    ckpt_path: Path,
    device: str,
    input_size: int,
    score_thresh: float,
    max_det: int = 300,
    batch_size: int = 1,
):
    """Wrap an Ultralytics YOLO checkpoint (needs RGB->BGR; labels already 0-based)."""
    B.require("ultralytics", "pip install ultralytics")
    from ultralytics import YOLO

    model = YOLO(str(ckpt_path))
    names = getattr(model, "names", {}) or {}
    print(
        f"loaded Ultralytics {ckpt_path.name} "
        f"({len(names)} classes, imgsz={input_size}, max_det={max_det})"
    )

    def predict(crop: np.ndarray):
        bgr = np.ascontiguousarray(crop[..., ::-1])  # RGB -> BGR
        r = model.predict(
            bgr,
            imgsz=input_size,
            conf=score_thresh,
            max_det=max_det,
            device=device,
            verbose=False,
            quantize="fp16" if _HALF_PRECISION else None,
        )[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))
        return (
            b.xyxy.cpu().numpy(),
            b.conf.cpu().numpy(),
            b.cls.cpu().numpy().astype(int),
        )  # already 0-based

    def predict_batch(crops: list[np.ndarray]):
        bgrs = [np.ascontiguousarray(c[..., ::-1]) for c in crops]
        rs = model.predict(
            bgrs,
            imgsz=input_size,
            conf=score_thresh,
            max_det=max_det,
            device=device,
            verbose=False,
            quantize="fp16" if _HALF_PRECISION else None,
        )
        out = []
        for r in rs:
            b = r.boxes
            if b is None or len(b) == 0:
                out.append((np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)))
            else:
                out.append(
                    (
                        b.xyxy.cpu().numpy(),
                        b.conf.cpu().numpy(),
                        b.cls.cpu().numpy().astype(int),
                    )
                )
        return out

    return TorchDetectorAdapter(
        predict,
        input_size=input_size,
        predict_batch_fn=predict_batch,
        batch_size=batch_size,
    ).with_names(names)


RTV4_ROOT = (
    Path(__file__).resolve().parents[1] / "training" / "third_party" / "RT-DETRv4"
)


def load_detector_coreml(
    mlmodel_path: Path, input_size: int, score_thresh: float, max_det: int = 300
):
    """Wrap a Core ML YOLO export; raw (1, 4+nc, 8400) head decoded here in numpy."""
    import coremltools as ct
    import cv2

    ml = ct.models.MLModel(str(mlmodel_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    num_classes = 10  # VisDrone YOLO checkpoint: 0..9
    raw_ch = 4 + num_classes

    def _decode(raw: np.ndarray, scale_x: float, scale_y: float):
        """(1, 4+nc, N) -> (boxes, scores, labels), matching Ultralytics semantics."""
        t = raw.reshape(raw_ch, -1)
        logits = t[4:]
        best = logits.argmax(0)
        cols = np.arange(len(best))
        conf = logits[best, cols]  # export already ends in sigmoid
        keep = conf >= score_thresh
        if not keep.any():
            return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))
        b = t[:4, keep]
        ctr = np.empty((keep.sum(), 4))
        ctr[:, 0] = (b[0] - b[2] / 2) * scale_x
        ctr[:, 1] = (b[1] - b[3] / 2) * scale_y
        ctr[:, 2] = (b[0] + b[2] / 2) * scale_x
        ctr[:, 3] = (b[1] + b[3] / 2) * scale_y
        scores_k = conf[keep]
        idx = best[keep]
        k = min(1000, len(scores_k))
        top = np.argpartition(scores_k, -k)[-k:]
        ctr, scores_k, idx = ctr[top], scores_k[top], idx[top]
        order = scores_k.argsort()[::-1]
        ctr, scores_k, idx = ctr[order], scores_k[order], idx[order]
        # class-wise greedy NMS (vectorised IoU)
        x1, y1, x2, y2 = ctr[:, 0], ctr[:, 1], ctr[:, 2], ctr[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        keep_out: list[int] = []
        suppressed = np.zeros(len(ctr), dtype=bool)
        for i in range(len(ctr)):
            if suppressed[i]:
                continue
            keep_out.append(i)
            if len(keep_out) >= max_det:
                break
            xx1 = np.maximum(x1[i], x1[i + 1 :])
            yy1 = np.maximum(y1[i], y1[i + 1 :])
            xx2 = np.minimum(x2[i], x2[i + 1 :])
            yy2 = np.minimum(y2[i], y2[i + 1 :])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            ov = inter / (areas[i] + areas[i + 1 :] - inter)
            suppressed[(i + 1) :] |= ov > 0.45
        sel = np.asarray(keep_out, dtype=int)
        return (ctr[sel], scores_k[sel], idx[sel].astype(int))

    def predict(crop: np.ndarray):
        if crop.shape[0] != input_size or crop.shape[1] != input_size:
            r = cv2.resize(
                crop, (input_size, input_size), interpolation=cv2.INTER_LINEAR
            )
        else:
            r = crop
        from PIL import Image

        im = Image.fromarray(r)
        raw = np.array(next(iter(ml.predict({"image": im}).values())))
        return _decode(raw, crop.shape[1] / input_size, crop.shape[0] / input_size)

    def predict_batch(crops: list[np.ndarray]):
        return [predict(c) for c in crops]

    print(f"loaded Core ML {mlmodel_path.name} (CPU_AND_NE, {num_classes} classes)")
    return TorchDetectorAdapter(
        predict, input_size=input_size, predict_batch_fn=predict_batch, batch_size=1
    )


def load_detector_rtv4(
    ckpt_path: Path,
    config_path: Path,
    device: str,
    input_size: int,
    score_thresh: float,
    max_det: int = 300,
    batch_size: int = 1,
):
    """Wrap a dronefreak RT-DETRv4 checkpoint (labels 0-based, 10 VisDrone classes)."""
    if not RTV4_ROOT.is_dir():
        raise SystemExit(
            f"{RTV4_ROOT} not found -> git clone "
            "https://github.com/dronefreak/RT-DETRv4 there"
        )
    sys.path.insert(0, str(RTV4_ROOT))
    from engine.core import YAMLConfig  # noqa: E402 (upstream module)

    cfg = YAMLConfig(str(config_path), resume=str(ckpt_path))
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    # upstream torch_inf.py path: explicit state-dict load, then deploy()
    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    state = (
        checkpoint.get("ema", {}).get("module")
        if "ema" in checkpoint
        else checkpoint["model"]
    )
    cfg.model.load_state_dict(state)
    model = cfg.model.deploy().to(device)
    post = cfg.postprocessor.deploy()
    eval_size = cfg.yaml_cfg.get("eval_spatial_size") or [input_size, input_size]
    print(
        f"loaded RT-DETRv4 from {ckpt_path.name} "
        f"(eval_spatial_size={eval_size}, max_det={max_det})"
    )

    import torch.nn.functional as TF

    @torch.inference_mode()
    def _forward(crops: list[np.ndarray]):
        """crops -> list of (boxes, scores, labels), each in its crop frame."""
        ts = [
            torch.from_numpy(np.array(c, copy=True))
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
            .to(device)
            for c in crops
        ]
        # edge-clipped tiles differ in raw size: resize each crop to
        # eval_spatial_size first, then stack
        ts = [
            TF.interpolate(
                t[None], size=tuple(eval_size), mode="bilinear", align_corners=False
            )[0]
            for t in ts
        ]
        t = torch.stack(ts)
        raw = model(t)
        sizes = torch.tensor(
            [[c.shape[1], c.shape[0]] for c in crops], device=device
        )  # (width, height) per crop
        lab, box, sco = post(raw, sizes)
        out = []
        for j in range(len(crops)):
            lj, bj, sj = lab[j], box[j], sco[j]
            keep = (sj >= score_thresh) & (lj < 10)
            bj, sj, lj = bj[keep], sj[keep], lj[keep]
            if len(bj) > max_det:
                idx = torch.argsort(sj, descending=True)[:max_det]
                bj, sj, lj = bj[idx], sj[idx], lj[idx]
            out.append(
                (bj.cpu().numpy(), sj.cpu().numpy(), lj.cpu().numpy().astype(int))
            )
        return out

    def predict(crop: np.ndarray):
        return _forward([crop])[0]

    def predict_batch(crops: list[np.ndarray]):
        return _forward(crops)

    return TorchDetectorAdapter(
        predict,
        input_size=input_size,
        predict_batch_fn=predict_batch,
        batch_size=batch_size,
    )


def load_detector(
    ckpt_path: Path,
    device: str,
    input_size: int,
    score_thresh: float,
    max_det: int = 300,
):
    """Wrap a trained torchvision detector in the uavdet Detector interface."""
    from train import build_model  # same directory

    ckpt = torch.load(ckpt_path, map_location="cpu")
    arch = ckpt.get("arch", "fasterrcnn")
    model = build_model(
        arch,
        num_classes=ckpt.get("num_classes", 11),
        pretrained=False,
        min_size=input_size,
        max_size=input_size,
    )
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    print(f"loaded {arch} from {ckpt_path} (epoch {ckpt.get('epoch', '?')})")

    @torch.inference_mode()
    def predict(crop: np.ndarray):
        """crop -> (boxes_xyxy_in_crop, scores, labels)."""
        t = (
            torch.from_numpy(np.ascontiguousarray(crop))
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
            .to(device)
        )
        out = model([t])[0]
        keep = out["scores"] >= score_thresh
        # labels are VisDrone 1..10; uavdet expects 0-based class indices
        return (
            out["boxes"][keep].cpu().numpy(),
            out["scores"][keep].cpu().numpy(),
            out["labels"][keep].cpu().numpy() - 1,
        )

    return TorchDetectorAdapter(predict, input_size=input_size)


# DAT driven by the density network instead of a detector coarse pass
class DensityNetPolicy(Policy):
    """DAT whose density map comes from the density net (coarse pass charged at its equivalent GFLOPs input)."""

    def __init__(
        self,
        cfg: DATConfig,
        model,
        spec,
        device: str,
        gflops: float,
        cost_model: CostModel,
        objective: str = "density",
        name: str = "DAT-net",
    ):
        self.cfg = cfg
        self.model = model
        self.spec = spec
        self.device = device
        self.objective = objective
        self.name = name
        # GFLOPs -> equivalent square input edge under the same cost model
        px = gflops / max(1e-9, cost_model.gflops_per_megapixel) * 1e6
        self.equiv_input = max(1, int(round(px**0.5)))
        self.gflops = gflops

    def plan(self, sample: Sample, detector: Detector):
        from density_net import predict_density_map
        from uavdet.types import Detections

        dmap = predict_density_map(
            self.model,
            sample.image,
            self.spec,
            device=self.device,
            cell_px=self.cfg.grid_cell_px,
            objective=self.objective,
        )
        p = plan_from_density(sample, dmap, self.cfg)  # fine tiles only

        # the density-net pass is carried as tiles[0] with precomputed empty
        # detections (charged at equiv_input), like DATPolicy's coarse pass
        coarse = Tile(0, 0, sample.width, sample.height, is_full_image=True)
        empty = Detections(
            boxes=np.zeros((0, 4), dtype=np.float64),
            scores=np.zeros(0, dtype=np.float64),
            labels=np.zeros(0, dtype=np.int64),
        )
        tiles = [coarse] + list(p.tiles)
        return (
            tiles,
            [True] + [False] * p.n_fine_tiles,
            {
                "inputs": [self.equiv_input] + [self.cfg.input_size] * p.n_fine_tiles,
                "precomputed": {0: empty},
                "dat_plan": p,
                "density_net_gflops": self.gflops,
                "density_net_equiv_input": self.equiv_input,
            },
        )


class RandomKPolicy(Policy):
    """Select K random tiles from the uniform 256-px grid (lower bound at same K)."""

    TILE_PX = 256

    def __init__(self, cfg, k: int, seed: int = 42):
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.name = f"random-{k}"

    def plan(self, sample, detector):
        tiles = plan_uniform(
            sample,
            UniformTilingConfig(
                tile_size=self.TILE_PX, overlap_ratio=0.2, include_full_image=False
            ),
        )
        if len(tiles) > self.k:
            idx = self.rng.choice(len(tiles), size=self.k, replace=False)
            tiles = [tiles[i] for i in sorted(idx)]
        return (
            tiles,
            [False] * len(tiles),
            {"inputs": [self.TILE_PX] * len(tiles), "precomputed": {}},
        )


class OracleKPolicy(RandomKPolicy):
    """Select the K tiles that maximise GT object coverage (upper bound; diagnostic only)."""

    def __init__(self, cfg, k: int):
        super().__init__(cfg, k)
        self.name = f"oracle-{k}"

    def plan(self, sample, detector):
        tiles = plan_uniform(
            sample,
            UniformTilingConfig(
                tile_size=self.TILE_PX, overlap_ratio=0.2, include_full_image=False
            ),
        )
        if len(tiles) > self.k:
            counts = []
            for t in tiles:
                m = (
                    (sample.boxes[:, 0] < t.x2)
                    & (sample.boxes[:, 2] > t.x1)
                    & (sample.boxes[:, 1] < t.y2)
                    & (sample.boxes[:, 3] > t.y1)
                )
                counts.append(int(m.sum()))
            order = np.argsort(counts)[::-1][: self.k]
            tiles = [tiles[i] for i in sorted(order)]
        return (
            tiles,
            [False] * len(tiles),
            {"inputs": [self.TILE_PX] * len(tiles), "precomputed": {}},
        )


def build_density_policies(
    cfg_base: dict, ckpt: Path, device: str, cost_model: CostModel, input_size: int
):
    """Load a density-net checkpoint and make one policy per operating point."""
    import torch
    from density_net import DensitySpec, build_model, count_gflops

    blob = torch.load(ckpt, map_location="cpu")
    spec = DensitySpec(**blob["spec"])
    arch = blob.get("arch", "tiny")
    objective = blob.get("objective", "density")
    model = build_model(arch, spec, objective, pretrained=False)
    model.load_state_dict(blob["model"])
    model.eval().to(device)
    gflops, params = count_gflops(model.cpu(), spec.input_size)
    model.to(device)
    print(
        f"loaded density net {arch}/{objective} from {ckpt} "
        f"({gflops:.2f} GFLOPs, {params:.2f}M params)"
    )

    out = []
    # abs_floor must stay far below rel_thresh*peak so it never dominates
    abs_floor = 1e-6
    for tag, rel, ovl in (
        ("lean", 0.15, 0.05),
        ("balanced", 0.08, 0.10),
        ("safe", 0.05, 0.20),
    ):
        out.append(
            DensityNetPolicy(
                DATConfig(
                    rel_thresh=rel,
                    abs_thresh=abs_floor,
                    tile_overlap=ovl,
                    target_eff_px=16.0,
                    input_size=input_size,
                    name=f"DATnet-{tag}",
                ),
                model,
                spec,
                device,
                gflops,
                cost_model,
                objective,
                name=f"DATnet-{tag}",
            )
        )
    return out, {
        "arch": arch,
        "objective": objective,
        "gflops": gflops,
        "params_m": params,
        "checkpoint": str(ckpt),
    }


def build_policies(
    input_size: int, tiles: list[int], overlap: float, coarse_input: int
):
    """Same operating points as the prototype demo."""
    pols = [FullFramePolicy(input_size=input_size)]
    for t in tiles:
        pols.append(
            UniformPolicy(
                UniformTilingConfig(
                    tile_size=t,
                    overlap_ratio=overlap,
                    include_full_image=True,
                    name=f"uniform-{t}",
                ),
                input_size=input_size,
            )
        )
    for tag, rel, ovl, explore in (
        ("lean", 0.15, 0.05, 0),
        ("balanced", 0.08, 0.10, 0),
        ("safe(+explore)", 0.05, 0.20, 2),
    ):
        pols.append(
            DATPolicy(
                DATConfig(
                    coarse_input=coarse_input,
                    rel_thresh=rel,
                    tile_overlap=ovl,
                    target_eff_px=16.0,
                    explore_stride_tiles=explore,
                    input_size=input_size,
                    name=f"DAT-{tag}",
                )
            )
        )
    return pols


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--split-dir", default="VisDrone2019-DET-val")
    ap.add_argument(
        "--limit", type=int, default=None, help="evaluate only the first N images"
    )
    ap.add_argument("--input-size", type=int, default=640)
    ap.add_argument("--tiles", type=int, nargs="+", default=[512, 384])
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--score-thresh", type=float, default=0.05)
    ap.add_argument(
        "--coarse-input",
        type=int,
        default=1024,
        help="network input for the DAT coarse pass; this is the "
        "dominant knob on DAT's cost",
    )
    ap.add_argument(
        "--detector",
        default="auto",
        choices=["auto", "ultralytics", "torchvision", "rtv4", "coreml"],
        help="checkpoint family; auto inspects the file",
    )
    ap.add_argument(
        "--max-det",
        type=int,
        default=300,
        help="Ultralytics detection cap; 300 leaves 0.09%% of val "
        "objects unreachable, 100 leaves 11%%",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="batch multiple tiles per forward pass (Ultralytics & RT-DETRv4 only); "
        "higher values improve GPU utilisation but increase peak memory",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--density-net",
        type=Path,
        default=None,
        help="density-net checkpoint; adds the DATnet-* policies, "
        "the rows this thesis exists to produce",
    )
    ap.add_argument("--tag", default="visdrone_val")
    ap.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="run only policies whose name contains one of these "
        "substrings (baseline sweeps)",
    )
    ap.add_argument(
        "--soft-nms",
        action="store_true",
        help="decay instead of discard in tile-merge NMS (merging ablation)",
    )
    ap.add_argument("--soft-nms-sigma", type=float, default=0.5)
    ap.add_argument(
        "--noisy-or",
        action="store_true",
        help="merge stitched fragments with noisy-or score "
        "instead of max (merging ablation)",
    )
    args = ap.parse_args()

    device = B.pick_device(args.device)
    root = args.data_dir / args.split_dir
    if not str(args.split_dir).startswith("UAVDT") and not root.is_dir():
        raise SystemExit(f"{root} not found -> scripts/download_visdrone.py")
    if not args.checkpoint.exists():
        raise SystemExit(f"{args.checkpoint} not found -> scripts/train.py")

    family = args.detector
    if family == "auto":
        family = "ultralytics" if _is_ultralytics(args.checkpoint) else "torchvision"
        print(f"detector family: {family} (auto-detected)")
    if family == "ultralytics":
        detector = load_detector_ultralytics(
            args.checkpoint,
            device,
            args.input_size,
            args.score_thresh,
            args.max_det,
            args.batch_size,
        )
    elif family == "coreml":
        detector = load_detector_coreml(
            args.checkpoint, args.input_size, args.score_thresh, args.max_det
        )
    elif family == "rtv4":
        detector = load_detector_rtv4(
            args.checkpoint,
            args.checkpoint.parent / "rtdetrv4s_config.yaml",
            device,
            args.input_size,
            args.score_thresh,
            args.max_det,
            args.batch_size,
        )
    else:
        B.require("torchvision", "pip install torchvision")
        detector = load_detector(
            args.checkpoint, device, args.input_size, args.score_thresh
        )

    if str(args.split_dir).startswith("UAVDT"):
        seq_root = B.DATA_DIR / "UAVDT_raw" / "UAV-benchmark-M"
        gt_root = B.DATA_DIR / "UAVDT_motd" / "UAV-benchmark-MOTD_v1.0" / "GT"
        # native executors trained on {car,truck,bus} need UAVDT ids mapped
        # to 0/1/2 instead of the VisDrone indices (car=3, truck=5, bus=8)
        cmap = UAVDT_TO_YOLO
        dnames = getattr(detector, "names", None)
        if isinstance(dnames, dict) and set(str(v) for v in dnames.values()) == {
            "car",
            "truck",
            "bus",
        }:
            cmap = UAVDT_TO_NATIVE
            print("UAVDT-native executor detected: GT mapped to {car=0,truck=1,bus=2}")
        ds = UAVDTDataset(seq_root, gt_root, class_map=cmap)
    else:
        ds = VisDroneDataset(root)
    samples = [ds[i] for i in range(min(len(ds), args.limit or len(ds)))]
    print(f"{len(samples)} images from {root.name}  device={device}")

    merge_cfg = MergeConfig(
        soft_nms=args.soft_nms,
        soft_nms_sigma=args.soft_nms_sigma,
        stitch_score=("noisy_or" if args.noisy_or else "max"),
    )
    cost_model = CostModel()
    rows = []

    policies = build_policies(
        args.input_size, args.tiles, args.overlap, args.coarse_input
    )
    dnet_meta = None
    if args.density_net:
        if not args.density_net.exists():
            raise SystemExit(f"{args.density_net} not found -> train_density.py")
        dnet_policies, dnet_meta = build_density_policies(
            {}, args.density_net, device, cost_model, args.input_size
        )
        policies = policies + dnet_policies

    # Add Random-K and Oracle-K baselines at K ≈ DATnet-lean average
    k_target = 6  # rounded from DATnet-lean's 6.1 tiles/img
    policies.append(RandomKPolicy({}, k=k_target))
    policies.append(OracleKPolicy({}, k=k_target))

    if args.only:
        policies = [p for p in policies if any(s in p.name for s in args.only)]

    for policy in policies:
        detector.reset_stats()
        res = run_policy(
            samples, detector, policy, merge_cfg=merge_cfg, cost_model=cost_model
        )
        row = res.summary_row()
        rows.append(row)
        print(
            f"  {row['policy']:<16} AP {row['AP']:.3f}  "
            f"AP_t {row['AP_t']:.3f}  "
            f"tiles/img {row['tiles/img']:.1f}  "
            f"GFLOPs/img {row['GFLOPs/img']:.0f}"
        )

    # Normalise cost against the first uniform policy, as in the thesis tables.
    base = next((r for r in rows if r["policy"].startswith("uniform")), None)
    if base and base["GFLOPs/img"]:
        for r in rows:
            r["rel_cost"] = r["GFLOPs/img"] / base["GFLOPs/img"]

    out_csv = B.RESULTS_DIR / f"tiling_{args.tag}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    keys = ["policy"] + [k for k in keys if k != "policy"]
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    B.write_manifest(
        f"tiling_{args.tag}",
        {
            "checkpoint": str(args.checkpoint),
            "split_dir": str(root),
            "images": len(samples),
            "input_size": args.input_size,
            "tiles": args.tiles,
            "overlap": args.overlap,
            "score_thresh": args.score_thresh,
            "detector_family": family,
            "max_det": args.max_det,
            "device": device,
            "density_net": dnet_meta,
            "rows": rows,
        },
    )
    print(f"\nwrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
