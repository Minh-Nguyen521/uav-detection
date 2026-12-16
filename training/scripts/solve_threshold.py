#!/usr/bin/env python3
"""Solve the deployed density threshold on the validation split.

The threshold is solved on the validation (select) split only; the test-dev
split is never used for tuning -- it is reserved for final evaluation.
"""
from __future__ import annotations

import argparse
import csv as _csv
import json
import time
from pathlib import Path

import _bootstrap as B
import train_density as TD

B.require("torch", "pip install torch")
import torch  # noqa: E402

from density_net import build_model, count_gflops, DensitySpec  # noqa: E402


def solve_exact(ev: dict, min_occ: float, min_obj: float) -> dict | None:
    """Exact best threshold from raw per-tile arrays (not quantile samples)."""
    raw = ev.get("raw")
    if not raw:
        # fall back to the sampled sweep (older evaluate() without raw)
        ok = [r for r in ev["sweep"]
              if r["occupied_tile_recall"] >= min_occ
              and r["object_recall"] >= min_obj]
        return max(ok, key=lambda r: r["tile_skip_rate"]) if ok else None

    import numpy as np
    score = np.asarray(raw["tile_score"])
    occ = np.asarray(raw["tile_occupied"], dtype=bool)
    obj_best = np.asarray(raw["obj_best"])
    n_tiles = len(score)

    # candidate thresholds: every observed score, plus one that keeps all
    cands = np.unique(score)
    cands = np.concatenate([[-np.inf], cands])

    best = None
    for th in cands:
        chosen = score >= th
        occ_recall = (chosen & occ).sum() / max(1, occ.sum())
        obj_recall = (obj_best >= th).mean() if len(obj_best) else 1.0
        if occ_recall >= min_occ and obj_recall >= min_obj:
            skip = 1.0 - chosen.sum() / n_tiles
            if best is None or skip > best["tile_skip_rate"]:
                best = {
                    "threshold": float(th),
                    "tile_skip_rate": float(skip),
                    "occupied_tile_recall": float(occ_recall),
                    "object_recall": float(obj_recall),
                    "tiles_selected": int(chosen.sum()),
                }
    return best


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True,
                    help="any density checkpoint; typically the *_best.pth "
                         "of a finished run")
    ap.add_argument("--select-split", default="val",
                    choices=[s for s in TD.SPLIT_DIRS if s != "test-dev"],
                    help="split the threshold is solved on (test-dev is "
                         "refused: it is the scored split and must stay pure)")
    ap.add_argument("--min-recall", type=float, default=0.90,
                    help="occupied-tile recall bar of Section 1.5")
    ap.add_argument("--min-obj-recall", type=float, default=0.99,
                    help="object recall bar of Section 1.5")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--sweep-points", type=int, default=40)
    ap.add_argument("--margin", type=float, default=0.05,
                    help="safety margin added to both recall bars to "
                         "tighten the constraint, e.g. 0.05 solves for "
                         "occ>=0.95 and obj>=1.00, leaving headroom for "
                         "the val->test-dev shift. 0 keeps the exact bars.")
    ap.add_argument("--detector-gflops", type=float, default=28.6)
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    arch = state.get("arch")
    objective = state.get("objective", "binary")
    spec = DensitySpec(**state["spec"])

    stem_no_seed = args.checkpoint.stem
    mdir = B.model_dir(stem_no_seed)
    report_path = mdir / f"{mdir.name}.json"

    print(f"checkpoint {args.checkpoint.name}  (epoch {state.get('epoch')}, "
          f"best val {state.get('val_loss')})")
    print(f"solving threshold on {args.select_split} (the select split; "
          f"test-dev transfer stays pure evaluation)")

    device = B.pick_device(args.device)
    model = build_model(arch, spec, objective, pretrained=False).to(device)
    model.load_state_dict(state["model"])
    gflops, params = count_gflops(model.cpu(), spec.input_size)
    model.to(device)
    print(f"cost {gflops:.2f} GFLOPs   {params:.2f}M params   device {device}")

    split_root = args.data_dir / TD.SPLIT_DIRS[args.select_split]
    if not split_root.is_dir():
        raise SystemExit(f"{split_root} not found")
    ds = TD.DensityDataset(split_root, spec)

    t0 = time.perf_counter()
    ev = TD.evaluate(model, ds, spec, device, args.tile, args.overlap,
                     objective, n_points=args.sweep_points)
    op = solve_exact(ev, min(1.0, args.min_recall + args.margin),
                     min(1.0, args.min_obj_recall + args.margin))

    csv_path = mdir / f"{args.checkpoint.stem}_curve.csv"
    TD.report(ev, gflops, params, args.detector_gflops, csv_path)

    # Merge into the run's report json; create a minimal one if missing.
    rep = {}
    if report_path.is_file():
        try:
            rep = json.loads(report_path.read_text())
        except json.JSONDecodeError:
            print(f"[warn] {report_path} is not valid json; overwriting")
    rep.update({
        "run": rep.get("run", stem_no_seed),
        "arch": arch, "objective": objective,
        "spec": spec.__dict__, "gflops": gflops, "params_m": params,
        "detector_gflops": args.detector_gflops,
        "tile": args.tile, "overlap": args.overlap,
        "eval": {k: v for k, v in ev.items() if k != "raw"},
        "operating_point": op,
        "threshold_source": {
            "checkpoint": str(args.checkpoint),
            "epoch": state.get("epoch"),
            "select_split": args.select_split,
            "min_recall": args.min_recall,
            "min_obj_recall": args.min_obj_recall,
            "margin": args.margin,
            "solved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "curve_csv": str(csv_path),
        "total_seconds": time.perf_counter() - t0,
    })
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(rep, indent=1))
    print(f"\ncurve   {csv_path}")
    print(f"report  {report_path}")
    if op:
        print(f"deployed threshold {op['threshold']:.4f} "
              f"(skip {op['tile_skip_rate']:.3f}, "
              f"occ {op['occupied_tile_recall']:.3f}, "
              f"obj {op['object_recall']:.4f})")
    else:
        print("[fail] no threshold clears the recall bar on the select split")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
