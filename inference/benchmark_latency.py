#!/usr/bin/env python3
"""Wall-clock latency benchmark for DAT stage-1 (optionally with detector)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys as _sys

_sys.path.insert(
    0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "training" / "scripts")
)
import _bootstrap as B
from density_net import DensitySpec, build_model, integrate_tiles, _resample_sum_preserving
from grid import tile_grid

CELL_PX = 32


def load_checkpoint(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    spec = DensitySpec(**state["spec"])
    model = build_model(state["arch"], spec, objective=state.get("objective", "binary"))
    model.load_state_dict(state["model"])
    model.eval()
    return model, spec


def read_val_stems(prepared: Path) -> list[str]:
    f = prepared / "splits" / "val.txt"
    return [s.strip() for s in f.read_text().splitlines() if s.strip()]


def load_threshold(ckpt_name: str) -> float:
    """Deployed threshold from the run's report json."""
    stem = ckpt_name.replace("_best", "").replace("_best_recall", "")
    p = B.RESULTS_DIR / f"{stem}.json"
    rep = json.loads(p.read_text())
    return float(rep["logging"]["report"]["threshold"])


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--yolo-weights", type=Path, default=None)
    ap.add_argument(
        "--detector-ms-per-tile",
        type=float,
        default=None,
        help="measured detector latency per tile; bypasses YOLO",
    )
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    ckpt = args.checkpoint or (B.CKPT_DIR / "density" / "density_tiny_in512_seed42.pth")
    device = args.device or B.pick_device()
    threshold = load_threshold(ckpt.stem)
    print(f"checkpoint {ckpt.name}  threshold {threshold:.4f}  device {device}")

    model, spec = load_checkpoint(ckpt)
    model = model.to(device)

    data_dir = B.DATA_DIR / "VisDrone2019-DET-val" / "images"
    stems = read_val_stems(B.DATA_DIR / "prepared")
    files = [data_dir / f"{s}.jpg" for s in stems if (data_dir / f"{s}.jpg").exists()]
    files = files[: args.frames + args.warmup]
    print(f"frames: {len(files)} (+{args.warmup} warmup)")

    from PIL import Image

    prep_ms, infer_ms, select_ms = [], [], []
    keep_fracs, n_tiles_list = [], []

    for f in files:
        # decode outside the timing: both pipelines pay it identically
        with Image.open(f) as im:
            full = np.asarray(im.convert("RGB"))
        h, w = full.shape[:2]

        # 1. preprocess
        t0 = time.perf_counter()
        x = torch.from_numpy(full).permute(2, 0, 1).float().div_(255.0)
        x = x[None].to(device)
        t = F.interpolate(
            x, size=(spec.input_size, spec.input_size), mode="bilinear", align_corners=False
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        prep_ms.append((time.perf_counter() - t0) * 1e3)

        # 2. density net forward + sigmoid
        t0 = time.perf_counter()
        logits = model(t)
        fmap = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        infer_ms.append((time.perf_counter() - t0) * 1e3)

        # 3. tile scoring + selection (CPU)
        t0 = time.perf_counter()
        gh = max(1, int(np.ceil(h / CELL_PX)))
        gw = max(1, int(np.ceil(w / CELL_PX)))
        dens = _resample_sum_preserving(fmap, gh, gw)
        tiles = tile_grid(w, h, args.tile, args.overlap)
        scores = integrate_tiles(dens, w, h, tiles)
        keep = scores >= threshold
        select_ms.append((time.perf_counter() - t0) * 1e3)
        keep_fracs.append(keep.mean())
        n_tiles_list.append(len(tiles))

    n = args.frames
    prep_ms, infer_ms, select_ms = (
        np.array(prep_ms[args.warmup : args.warmup + n]),
        np.array(infer_ms[args.warmup : args.warmup + n]),
        np.array(select_ms[args.warmup : args.warmup + n]),
    )
    keep_fracs = np.array(keep_fracs[args.warmup : args.warmup + n])
    n_tiles_list = np.array(n_tiles_list[args.warmup : args.warmup + n])
    stage1 = prep_ms + infer_ms + select_ms

    med = lambda a: float(np.median(a))
    p95 = lambda a: float(np.percentile(a, 95))

    print(f"\n  {'component':<24}{'median ms':>10}{'p95 ms':>10}{'mean ms':>10}")
    for name, arr in (
        ("preprocess", prep_ms),
        ("density-net fwd", infer_ms),
        ("tile select (cpu)", select_ms),
        ("stage-1 total", stage1),
    ):
        print(f"  {name:<24}{med(arr):>10.2f}{p95(arr):>10.2f}{arr.mean():>10.2f}")

    print(f"\n  tiles/frame  mean {n_tiles_list.mean():.1f}  " f"(sd {n_tiles_list.std():.1f})")
    print(f"  keep ratio   mean {keep_fracs.mean():.3f}  " f"-> skip {1 - keep_fracs.mean():.3f}")

    det_ms = args.detector_ms_per_tile
    if det_ms is None and args.yolo_weights and args.yolo_weights.is_file():
        det_ms = bench_yolo(args.yolo_weights, args, device)

    if det_ms is not None:
        tpf = n_tiles_list.mean()  # tiles per frame
        full_ms = det_ms * tpf
        dat_ms = stage1.mean() + det_ms * (keep_fracs.mean() * tpf)
        print(
            f"\n  detector latency   {det_ms:.2f} ms/tile "
            f"(per frame: {det_ms * tpf:.1f} ms at {tpf:.0f} tiles)"
        )
        print(f"  FULL pipeline   {full_ms:>8.1f} ms/frame")
        print(
            f"  DAT  pipeline   {dat_ms:>8.1f} ms/frame "
            f"(stage1 {stage1.mean():.1f} + detector "
            f"{det_ms * keep_fracs.mean() * tpf:.1f})"
        )
        print(
            f"  wall-clock saving  {1 - dat_ms / full_ms:.1%}  "
            f"(GFLOPs-model saving: {1 - (0.59 + keep_fracs.mean() * 29) / 29:.1%})"
        )
    else:
        print("\n  (supply --detector-ms-per-tile or --yolo-weights for " "end-to-end numbers)")

    if args.save:
        B.write_manifest(
            "benchmark_latency",
            {
                "checkpoint": str(ckpt),
                "device": device,
                "threshold": threshold,
                "frames": int(len(keep_fracs)),
                "prep_ms_median": med(prep_ms),
                "infer_ms_median": med(infer_ms),
                "select_ms_median": med(select_ms),
                "stage1_ms_median": med(stage1),
                "keep_ratio_mean": float(keep_fracs.mean()),
                "tiles_per_frame_mean": float(n_tiles_list.mean()),
                "detector_ms_per_tile": det_ms,
            },
        )
        print("\nsaved results/benchmark_latency.json")
    return 0


def bench_yolo(weights: Path, args, device: str) -> float:
    """Mean per-tile detector latency on dummy 256px tiles, warm."""
    from ultralytics import YOLO

    m = YOLO(str(weights))
    dummy = np.random.randint(0, 255, (args.tile, args.tile, 3), np.uint8)
    for _ in range(5):
        m.predict(dummy, imgsz=640, device=device, verbose=False)
    N = 40
    t0 = time.perf_counter()
    for _ in range(N):
        m.predict(dummy, imgsz=640, device=device, verbose=False)
    per = (time.perf_counter() - t0) / N * 1e3
    print(f"\n  [yolo] {per:.2f} ms/tile (single-tile predict, imgsz 640, warm)")
    return per


if __name__ == "__main__":
    raise SystemExit(main())
