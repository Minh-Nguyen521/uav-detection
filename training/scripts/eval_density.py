#!/usr/bin/env python3
"""Evaluate a density checkpoint on val or test-dev with the deployed threshold."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import _bootstrap as B
from density_net import DensitySpec, build_model, count_gflops
import train_density as TD

SPLIT_DIRS = {"val": "VisDrone2019-DET-val",
              "test-dev": "VisDrone2019-DET-test-dev"}


def load_threshold(report_stem: str, results_dir: Path) -> float | None:
    """Deployed threshold from the run's report json, if present."""
    # checkpoint stems drop the objective (e.g. density_tiny_in512_seed42) while
    # report names may carry it (density_tiny_binary_in512_seed42) — cover both,
    # plus the _best/_best_recall suffix variants.
    candidates: list[Path] = []
    # canonical report of the new per-model layout is <folder>/<folder>.json
    candidates.append(results_dir / f"{results_dir.name}.json")
    for stem in dict.fromkeys(
            [report_stem,
             report_stem.replace("_best", ""),
             report_stem.replace("_best_recall", "")]):
        candidates.append(results_dir / f"{stem}.json")
        base, _, tail = stem.partition("_in")
        if tail:
            candidates.append(results_dir / f"{base}_binary_in{tail}.json")
    for cand in candidates:
        if cand.is_file():
            try:
                rep = json.loads(cand.read_text())
            except json.JSONDecodeError:
                continue
            # report layouts: logging.report.threshold (current) or
            # top-level operating_point.threshold (older evals)
            try:
                return float(rep["logging"]["report"]["threshold"])
            except (KeyError, TypeError):
                pass
            try:
                return float(rep["operating_point"]["threshold"])
            except (KeyError, TypeError):
                pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=list(SPLIT_DIRS),
                    help="VisDrone split to evaluate on")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override; default = deployed threshold from the run "
                         "report (solved on select, never on this split)")
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--detector-gflops", type=float, default=28.6)
    ap.add_argument("--sweep-points", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    spec = DensitySpec(**state["spec"])
    arch = state["arch"]
    objective = state.get("objective", "binary")
    device = B.pick_device(args.device)

    model = build_model(arch, spec, objective=objective)
    model.load_state_dict(state["model"])
    model.eval().to(device)
    gflops, params = count_gflops(model.cpu(), spec.input_size)
    model.to(device)

    root = args.data_dir / SPLIT_DIRS[args.split]
    if not root.is_dir():
        raise SystemExit(f"{root} not found -> scripts/download_visdrone.py")
    ds = TD.DensityDataset(root, spec, limit=args.limit)

    stem = args.checkpoint.stem
    deployed = args.threshold
    if deployed is None:
        deployed = load_threshold(stem, B.model_dir(stem))
    if deployed is None:
        raise SystemExit(
            "no --threshold given and no report json found for this run; "
            "pass --threshold explicitly")

    print(f"checkpoint {args.checkpoint.name}  (epoch {state.get('epoch')})")
    print(f"arch {arch}  objective {objective}  grid {spec.grid}x{spec.grid}")
    print(f"cost {gflops:.2f} GFLOPs   {params:.2f}M params   device {device}")
    print(f"split {args.split}: {len(ds)} images")
    print(f"threshold {deployed:.4f} "
          f"({'from run report (select-split)' if args.threshold is None else 'manual'})")

    t0 = time.perf_counter()
    ev = TD.evaluate(model, ds, spec, device, args.tile, args.overlap,
                     objective, n_points=args.sweep_points)
    sweep = ev["sweep"]

    print(f"evaluated {len(ds)} images in {time.perf_counter()-t0:.0f}s")
    print(f"tiles {ev['tiles_total']}  occupied {ev['tiles_occupied']}  "
          f"objects {ev['objects']}")
    print(f"empty-tile fraction {ev['empty_tile_fraction']:.3f} (the ceiling)")

    # metrics at the deployed threshold: nearest swept threshold <= deployed
    # (conservative side).
    below = [r for r in sweep if r["threshold"] <= deployed]
    at = max(below, key=lambda r: r["threshold"]) if below else sweep[0]
    print(f"\n  at threshold {at['threshold']:.4f} "
          f"(nearest swept <= {deployed:.4f}):")
    print(f"    skip rate          {at['tile_skip_rate']:.3f}")
    print(f"    occupied-tile recall {at['occupied_tile_recall']:.3f}")
    print(f"    object recall        {at['object_recall']:.4f}")

    # bars
    cheap = gflops <= 0.10 * args.detector_gflops
    occ_ok = at["occupied_tile_recall"] >= 0.90
    obj_ok = at["object_recall"] >= 0.99
    ceiling = ev["empty_tile_fraction"]
    realised = at["tile_skip_rate"] / ceiling if ceiling > 0 else 0.0
    print("\n  --- Section 1.5 criteria ---")
    print(f"  cost <= 10% of detector pass   {'PASS' if cheap else 'FAIL'}"
          f"  ({100*gflops/args.detector_gflops:.1f}%)")
    print(f"  occupied-tile recall >= 0.90  {'PASS' if occ_ok else 'FAIL'}"
          f"  ({at['occupied_tile_recall']:.3f})")
    print(f"  object recall >= 0.99         {'PASS' if obj_ok else 'FAIL'}"
          f"  ({at['object_recall']:.4f})")
    print(f"  ceiling realised              "
          f"{realised:.1%} ({at['tile_skip_rate']:.3f}/{ceiling:.3f})")

    # persist: curve csv + compact manifest, namespaced by split
    name = f"{stem}_eval-{args.split.replace('-', '')}"
    csv_path = B.model_dir(stem) / f"{args.checkpoint.stem}_eval-{args.split}_curve.csv"
    import csv as _csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(sweep[0]))
        w.writeheader(); w.writerows(sweep)

    manifest = {
        "script": "eval_density.py",
        "checkpoint": str(args.checkpoint),
        "split": args.split, "images": len(ds),
        "threshold": deployed,
        "threshold_source": ("manual" if args.threshold is not None
                             else "run report (select split)"),
        "at_threshold": at,
        "gflops": gflops, "params_m": params,
        "tile": args.tile, "overlap": args.overlap,
        "bars": {"cost_ok": cheap, "occ_recall_ok": occ_ok,
                 "obj_recall_ok": obj_ok, "ceiling_realised": realised},
        "eval": ev,
        "curve_csv": str(csv_path),
    }
    mp = B.write_manifest(name, manifest, out_dir=B.model_dir(stem))
    print(f"\ncurve  {csv_path}")
    print(f"report {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
