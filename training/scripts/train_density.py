#!/usr/bin/env python3
"""Train the density network and evaluate its threshold curve."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import _bootstrap as B

B.require("torch", "pip install torch")
B.require("PIL", "pip install pillow")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from density_net import (DensitySpec, build_model, build_target,  # noqa: E402
                         count_gflops, integrate_tiles)
from uavdet.adapters.visdrone import parse_visdrone_annotation  # noqa: E402

SPLIT_DIRS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val"}


# Data
def load_boxes(ann: Path, w: int, h: int) -> np.ndarray:
    """Non-ignored boxes as absolute xyxy, clipped to the frame."""
    out = []
    if ann.exists():
        for o in parse_visdrone_annotation(ann):
            if o.ignored:
                continue
            x1, y1, x2, y2 = o.box_xyxy
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 - x1 > 1 and y2 - y1 > 1:
                out.append((x1, y1, x2, y2))
    return np.asarray(out, dtype=np.float64).reshape(-1, 4)


class DensityDataset(Dataset):
    """Whole frames, squashed to a square, with (density, scale) targets."""

    def __init__(self, root: Path, spec: DensitySpec, limit: int | None = None):
        from PIL import Image

        self.spec = spec
        self.root = Path(root)
        img_dir = self.root / "images"
        self.paths = sorted(p for p in img_dir.iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if limit:
            self.paths = self.paths[:limit]

        self.meta = []
        for p in self.paths:
            with Image.open(p) as im:
                w, h = im.size
            self.meta.append((w, h))
        # NB: do not keep a reference to the PIL module here; DataLoader
        # workers pickle the dataset and a module object is unpicklable.

    def __len__(self) -> int:
        return len(self.paths)

    def boxes_for(self, i: int) -> np.ndarray:
        w, h = self.meta[i]
        return load_boxes(self.root / "annotations" / (self.paths[i].stem + ".txt"), w, h)

    def __getitem__(self, i: int):
        from PIL import Image

        p = self.paths[i]
        w, h = self.meta[i]
        with Image.open(p) as im:
            im = im.convert("RGB").resize(
                (self.spec.input_size, self.spec.input_size), Image.BILINEAR)
            arr = np.asarray(im)

        dens, scale = build_target(self.boxes_for(i), w, h, self.spec)
        img = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0
        return img, torch.from_numpy(dens), torch.from_numpy(scale)


# Loss
def density_loss(pred: torch.Tensor, dens: torch.Tensor, scale: torch.Tensor,
                 objective: str, loss_scale: float, count_weight: float):
    """MSE on density (+ masked MSE on scale), or BCE for the binary ablation.

    ``count_weight`` adds |sum(pred) - sum(gt)|: per-cell MSE is happy to
    smear mass locally; the count term penalises getting the total wrong,
    which is what tile selection integrates.
    """
    if objective == "binary":
        occ = (dens > 1e-6).float()
        return F.binary_cross_entropy_with_logits(pred[:, 0], occ), {}

    p_d = pred[:, 0]
    l_dens = F.mse_loss(p_d * loss_scale, dens * loss_scale)

    mask = (dens > 1e-6).float()
    denom = mask.sum().clamp_min(1.0)
    l_scale = (((pred[:, 1] - scale) ** 2) * mask).sum() / denom

    l_count = (p_d.sum(dim=(1, 2)) - dens.sum(dim=(1, 2))).abs().mean()

    total = l_dens + l_scale + count_weight * l_count
    return total, {"dens": l_dens.detach().item(),
                   "scale": l_scale.detach().item(),
                   "count": l_count.detach().item()}


# Evaluation
def tile_grid(w: int, h: int, tile: int, overlap: float):
    """Same grid as prepare_data.py and make_tiles.py. Must not drift."""
    step = max(1, int(round(tile * (1.0 - overlap))))
    xs = list(range(0, max(1, w - tile + 1), step))
    ys = list(range(0, max(1, h - tile + 1), step))
    if not xs or xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    if not ys or ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in ys for x in xs]


@torch.no_grad()
def evaluate(model, ds: DensityDataset, spec: DensitySpec, device: str,
             tile: int, overlap: float, objective: str,
             n_points: int = 40) -> dict:
    """Exact threshold curve over the whole split (raw per-tile arrays)."""
    model.eval()
    scores, occupied, obj_best = [], [], []
    abs_err = 0.0

    for i in range(len(ds)):
        img, _, _ = ds[i]
        w, h = ds.meta[i]
        boxes = ds.boxes_for(i)

        pred = model(img[None].to(device))[0].float().cpu().numpy()
        dmap = (1.0 / (1.0 + np.exp(-pred[0])) if objective == "binary"
                else np.clip(pred[0], 0.0, None))
        if objective != "binary":
            abs_err += abs(float(dmap.sum()) - len(boxes))

        tl = tile_grid(w, h, tile, overlap)
        s = integrate_tiles(dmap, w, h, tl)

        # Occupied = a box centre lands in the tile (same as prepare_data.py).
        if len(boxes):
            cx = (boxes[:, 0] + boxes[:, 2]) / 2
            cy = (boxes[:, 1] + boxes[:, 3]) / 2
        else:
            cx = cy = np.zeros(0)

        occ = np.zeros(len(tl), dtype=bool)
        best = np.full(len(boxes), -np.inf)
        for k, (x1, y1, x2, y2) in enumerate(tl):
            if not len(cx):
                continue
            inside = (cx >= x1) & (cx < x2) & (cy >= y1) & (cy < y2)
            if inside.any():
                occ[k] = True
                best[inside] = np.maximum(best[inside], s[k])

        scores.append(s)
        occupied.append(occ)
        if len(boxes):
            obj_best.append(best)

    score = np.concatenate(scores) if scores else np.zeros(0)
    occ = np.concatenate(occupied) if occupied else np.zeros(0, bool)
    ob = np.concatenate(obj_best) if obj_best else np.zeros(0)

    n_tiles, n_occ, n_obj = len(score), int(occ.sum()), len(ob)

    # Sample where the distribution lives, plus 0 (keep everything) and just
    # above the max (keep nothing), so both ends of the curve are present.
    qs = np.unique(np.quantile(score, np.linspace(0.0, 1.0, n_points))) \
        if n_tiles else np.zeros(1)
    thresholds = np.unique(np.concatenate([[0.0], qs, [float(score.max()) + 1e-6
                                                       if n_tiles else 1.0]]))

    rows = []
    for th in thresholds:
        chosen = score >= th
        rows.append({
            "threshold": float(th),
            "tile_skip_rate": 1.0 - chosen.sum() / max(1, n_tiles),
            "occupied_tile_recall": float((chosen & occ).sum()) / max(1, n_occ),
            "selection_precision": float((chosen & occ).sum())
            / max(1, int(chosen.sum())),
            "object_recall": float((ob >= th).sum()) / max(1, n_obj),
            "tiles_selected": int(chosen.sum()),
        })
    return {
        "images": len(ds), "tiles_total": n_tiles,
        "tiles_occupied": n_occ, "objects": n_obj,
        "empty_tile_fraction": 1.0 - n_occ / max(1, n_tiles),
        "count_mae": abs_err / max(1, len(ds)),
        "sweep": rows,
        # raw arrays for the exact threshold solve; stripped from the report.
        "raw": {"tile_score": score.tolist(),
                "tile_occupied": occ.tolist(),
                "obj_best": ob.tolist()},
    }


def operating_point(ev: dict, min_recall: float = 0.90) -> dict | None:
    """Cheapest configuration that still clears the recall bar."""
    ok = [r for r in ev["sweep"] if r["occupied_tile_recall"] >= min_recall]
    return max(ok, key=lambda r: r["tile_skip_rate"]) if ok else None


def report(ev: dict, gflops: float, params: float, detector_gflops: float,
           csv_path: Path | None = None) -> None:
    print(f"\n  images {ev['images']}   tiles {ev['tiles_total']}   "
          f"objects {ev['objects']}")
    print(f"  empty-tile fraction {ev['empty_tile_fraction']:.3f}"
          f"   (the ceiling on what skipping can save)")
    print(f"  count MAE {ev['count_mae']:.1f} objects/image")
    print(f"  cost {gflops:.2f} GFLOPs, {params:.2f}M params"
          f"   = {100*gflops/max(1e-9, detector_gflops):.1f}% of a "
          f"{detector_gflops:.0f}-GFLOP detector pass")

    # Show only rows around the decision boundary; full curve goes to CSV.
    print(f"\n  {'thresh':>9} {'skip':>8} {'occ-recall':>11} {'obj-recall':>11}")
    shown = [r for r in ev["sweep"]
             if 0.02 < r["tile_skip_rate"] < 0.995][:: max(1, len(ev["sweep"]) // 14)]
    for r in shown:
        print(f"  {r['threshold']:9.4f} {r['tile_skip_rate']:8.3f} "
              f"{r['occupied_tile_recall']:11.3f} {r['object_recall']:11.3f}")

    if csv_path is not None:
        import csv as _csv
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(ev["sweep"][0]))
            w.writeheader()
            w.writerows(ev["sweep"])
        print(f"\n  curve -> {csv_path}")

    # Section 1.5 criteria: >=90% occupied-tile recall at <=1/10 detector cost.
    print("\n  --- Section 1.5 criteria ---")
    cheap = gflops <= 0.10 * detector_gflops
    print(f"  cost <= 10% of detector pass       "
          f"{'PASS' if cheap else 'FAIL'}  "
          f"({100*gflops/max(1e-9, detector_gflops):.1f}%)")
    best = operating_point(ev)
    if best is None:
        print("  occupied-tile recall >= 0.90       FAIL "
              "(no threshold reaches it)")
        return
    print(f"  occupied-tile recall >= 0.90       PASS "
          f"(at threshold {best['threshold']:.4f})")
    print(f"    skips {best['tile_skip_rate']:.1%} of tiles, "
          f"object recall {best['object_recall']:.3f}")

    # Downstream bar: DAT must realise >= 2/3 of the empty-tile fraction.
    ceiling = ev["empty_tile_fraction"]
    if ceiling > 0:
        realised = best["tile_skip_rate"] / ceiling
        verdict = ("PASS" if realised >= 2 / 3 else
                   "PARTIAL" if realised >= 0.5 else "FAIL")
        print(f"  fraction of the ceiling realised   {verdict}  "
              f"({best['tile_skip_rate']:.3f} / {ceiling:.3f} = {realised:.1%})")


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="tiny",
                    choices=["tiny", "tiny_wide", "resnet18", "vit_tiny",
                             "effnet_b0", "mbv3_small", "shufflenet",
                             "squeezenet"])
    ap.add_argument("--objective", default="density",
                    choices=["density", "binary"],
                    help="binary = occupancy classifier (simplification ablation)")
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--train-dir-override", type=str, default=None,
                    help="train from a different annotation root (e.g. "
                         "executor pseudo-GT instead of human GT)")
    ap.add_argument("--input-size", type=int, default=512)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--sigma-cells", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--loss-scale", type=float, default=100.0)
    ap.add_argument("--count-weight", type=float, default=0.01)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--detector-gflops", type=float, default=28.6,
                    help="cost of the pass being replaced; YOLOv8s @640 = 28.6")
    ap.add_argument("--sweep-points", type=int, default=40,
                    help="quantile samples along the threshold curve")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="continue from <checkpoint>'s last epoch (requires a "
                         "checkpoint saved with optimizer state)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    B.set_seed(args.seed)
    device = B.pick_device(args.device)

    spec = DensitySpec(input_size=args.input_size, stride=args.stride,
                       sigma_cells=args.sigma_cells)
    epochs = 2 if args.smoke else args.epochs
    tr_lim = 40 if args.smoke else args.train_limit
    ev_lim = 20 if args.smoke else args.eval_limit

    print(f"device {device}   arch {args.arch}   objective {args.objective}   "
          f"grid {spec.grid}x{spec.grid}")

    model = build_model(args.arch, spec, args.objective,
                        pretrained=not args.no_pretrained).to(device)
    gflops, params = count_gflops(model.cpu(), spec.input_size)
    model.to(device)
    print(f"cost {gflops:.2f} GFLOPs   {params:.2f}M params")

    val_root = args.data_dir / SPLIT_DIRS["val"]
    if not val_root.is_dir():
        raise SystemExit(f"{val_root} not found -> scripts/download_visdrone.py")
    val_ds = DensityDataset(val_root, spec, limit=ev_lim)

    run = f"density_{args.arch}_{args.objective}_in{spec.input_size}_seed{args.seed}"
    if args.train_dir_override:
        run = run + "_y9e"
    mdir = B.model_dir(run)
    mdir.mkdir(parents=True, exist_ok=True)
    out = args.checkpoint or (mdir / f"{run}.pth")
    best_path = out.with_name(out.stem + "_best" + out.suffix)
    history = []
    t0 = time.perf_counter()

    tr_root = args.data_dir / SPLIT_DIRS["train"]
    if args.train_dir_override:
        tr_root = args.data_dir / args.train_dir_override
    if not tr_root.is_dir():
        raise SystemExit(f"{tr_root} not found")
    print("indexing train...")
    tr_ds = DensityDataset(tr_root, spec, limit=tr_lim)
    print(f"  {len(tr_ds)} images")
    loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0 if args.smoke else args.workers,
                        pin_memory=(device == "cuda"), drop_last=False)

    # A held-out loss each epoch: distinguishes "still learning" from
    # "memorising".
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False,
                            num_workers=0 if args.smoke else args.workers)

    @torch.no_grad()
    def val_loss() -> float:
        model.eval()
        tot_v, n_v = 0.0, 0
        for img, dens, scale in val_loader:
            img, dens = img.to(device), dens.to(device)
            scale = scale.to(device)
            l, _ = density_loss(model(img), dens, scale, args.objective,
                                args.loss_scale, args.count_weight)
            tot_v += l.detach().item()
            n_v += 1
        return tot_v / max(1, n_v)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val = float("inf")
    start_ep = 0

    if args.resume:
        if not out.is_file():
            raise SystemExit(f"[resume] no checkpoint at {out}; "
                             "starting a fresh run instead")
        blob = torch.load(out, map_location=device, weights_only=False)
        if "optimizer" not in blob:
            raise SystemExit(
                f"[resume] {out} has no optimizer state (saved by an "
                "older train_density.py); cannot resume -- retrain")
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["optimizer"])
        sched.load_state_dict(blob["scheduler"])
        history = blob.get("history", [])
        start_ep = blob["epoch"] + 1
        best_val = blob.get("best_val", float("inf"))
        print(f"[resume] {out}: epoch {blob['epoch']} "
              f"(val {blob.get('val_loss', float('nan')):.4f}), "
              f"continuing from epoch {start_ep}")

    for ep in range(start_ep, epochs):
        model.train()
        tot, n, te = 0.0, 0, time.perf_counter()
        for img, dens, scale in loader:
            img, dens, scale = img.to(device), dens.to(device), scale.to(device)
            loss, parts = density_loss(model(img), dens, scale,
                                       args.objective, args.loss_scale,
                                       args.count_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach().item()
            n += 1
        sched.step()
        vl = val_loss()
        rec = {"epoch": ep, "loss": tot / max(1, n), "val_loss": vl,
               "seconds": time.perf_counter() - te,
               "lr": sched.get_last_lr()[0], **parts}
        history.append(rec)
        star = ""
        if vl < best_val:
            best_val, star = vl, "  <- best"
            torch.save({"arch": args.arch, "objective": args.objective,
                        "spec": spec.__dict__, "epoch": ep,
                        "val_loss": vl, "model": model.state_dict()}, best_path)
        print(f"  epoch {ep}: train {rec['loss']:.4f}  val {vl:.4f}"
              f"  ({rec['seconds']:.0f}s){star}")
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"arch": args.arch, "objective": args.objective,
                    "spec": spec.__dict__, "epoch": ep,
                    "val_loss": vl, "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "history": history, "best_val": best_val}, out)

    if best_path.is_file():
        blob = torch.load(best_path, map_location=device)
        model.load_state_dict(blob["model"])
        print(f"\nloaded best epoch {blob['epoch']} (val {blob['val_loss']:.4f})")

    manifest = {
        "run": run, "arch": args.arch, "objective": args.objective,
        "device": device, "seed": args.seed, "epochs": epochs,
        "batch_size": args.batch_size, "lr": args.lr,
        "spec": spec.__dict__, "gflops": gflops, "params_m": params,
        "detector_gflops": args.detector_gflops,
        "tile": args.tile, "overlap": args.overlap,
        "pretrained": not args.no_pretrained,
        "smoke": args.smoke, "history": history,
        "total_seconds": time.perf_counter() - t0,
        "checkpoint": str(out),
        "best_checkpoint": str(best_path),
        "next": ("solve the deployed threshold with "
                 "scripts/solve_threshold.py --checkpoint <best.pth>"),
    }
    mp = B.write_manifest(run, manifest, out_dir=mdir)
    print(f"\ncheckpoint {out}")
    print(f"manifest   {mp}")
    print("next: scripts/solve_threshold.py "
          f"--checkpoint {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
