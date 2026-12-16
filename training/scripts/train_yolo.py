#!/usr/bin/env python3
"""Train Ultralytics YOLO on the pre-tiled VisDrone dataset (speed baseline)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import _bootstrap as B

B.require("ultralytics",
          "pip install ultralytics   # YOLOv8/v11 training + val")

from ultralytics import YOLO  # noqa: E402


def make_epoch_logger(log_path: Path):
    """Per-epoch JSONL logger, appended across resumes.

    Written on-epoch (not post-hoc) because Colab sessions die mid-run.
    """
    import json

    def on_train_epoch_end(trainer):
        rec = {"epoch": int(trainer.epoch)}
        try:
            # trainer.loss carries grad_fn; detach before float() or every
            # logged run leaks the graph and torch warns about it.
            rec["train_loss"] = float(trainer.loss.detach()) \
                if hasattr(trainer.loss, "detach") else float(trainer.loss)
        except (TypeError, RuntimeError):
            rec["train_loss"] = None
        for k in ("box_loss", "cls_loss", "dfl_loss"):
            v = getattr(trainer, k, None)
            try:
                v = float(v.detach()) if hasattr(v, "detach") else float(v)
            except (TypeError, ValueError):
                v = None
            rec[k] = v
        try:
            rec["lr"] = float(trainer.optimizer.param_groups[0]["lr"])
        except (IndexError, AttributeError, TypeError):
            rec["lr"] = None
        # Validation runs every epoch by default (val=True); metrics land in
        # trainer.metrics once validate() has filled them.
        m = trainer.metrics or {}
        validator = getattr(trainer, "validator", None)
        if validator is not None:
            m = dict(m) if m else {}
            box = getattr(validator.metrics, "box", None)
            if box is not None:
                for src, dst in (("map", "mAP50-95"), ("map50", "mAP50"),
                                 ("map75", "mAP75"), ("mp", "precision"),
                                 ("mr", "recall")):
                    try:
                        m.setdefault(dst, float(getattr(box, src)))
                    except (TypeError, ValueError):
                        pass
            try:
                m.setdefault("fitness", float(validator.metrics.fitness))
            except (TypeError, ValueError, AttributeError):
                pass
        rec.update({k: v for k, v in m.items()
                    if isinstance(v, (int, float))})
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    return on_train_epoch_end


def metrics_dict(m, names: dict[int, str] | None) -> dict:
    """Pull numbers out of an Ultralytics DetMetrics, defensively
    (attribute surface moves between releases; missing -> null, not crash)."""
    box = getattr(m, "box", None)
    if box is None:
        return {"error": "no .box on metrics object"}

    def g(attr):
        v = getattr(box, attr, None)
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    out = {
        "mAP50-95": g("map"),
        "mAP50": g("map50"),
        "mAP75": g("map75"),
        "precision": g("mp"),
        "recall": g("mr"),
        "fitness": (float(getattr(m, "fitness", float("nan")))
                    if getattr(m, "fitness", None) is not None else None),
    }

    # Per-class AP50-95. box.maps is indexed by class id; box.ap_class_index
    # says which classes actually appeared in the split.
    maps = getattr(box, "maps", None)
    if maps is not None:
        try:
            out["per_class_mAP50-95"] = {
                (names or {}).get(i, str(i)): float(v)
                for i, v in enumerate(list(maps))
            }
        except Exception:
            pass

    speed = getattr(m, "speed", None)
    if isinstance(speed, dict):
        out["speed_ms"] = {k: float(v) for k, v in speed.items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolov8s.pt",
                    help="weights or .yaml; a .pt name is downloaded on first use")
    ap.add_argument("--data", type=Path, required=True,
                    help="data.yaml written by make_tiles.py")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr0", type=float, default=0.01,
                    help="initial learning rate (SGD default 0.01)")
    ap.add_argument("--lrf", type=float, default=0.01,
                    help="final LR factor: lr_final = lr0 * lrf "
                         "(cosine anneal over the run)")
    ap.add_argument("--warmup-epochs", type=float, default=3.0,
                    help="linear LR warmup at the start of the run")
    ap.add_argument("--optimizer", default="auto",
                    help="'auto' lets Ultralytics pick SGD/AdamW by batch; "
                         "explicit 'SGD'/'AdamW' keeps it reproducible")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", type=Path, default=None,
                    help="default: <training>/checkpoints/yolo")
    ap.add_argument("--log-dir", type=Path, default=None,
                    help="default: <training>/logs; put it on Drive so "
                         "epoch logs survive session crashes")
    ap.add_argument("--name", default=None,
                    help="run directory name; keep it stable to allow --resume")
    ap.add_argument("--resume", action="store_true",
                    help="continue <project>/<name>/weights/last.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0",
                    help="'0', '0,1', or 'cpu'")
    ap.add_argument("--max-det", type=int, default=300,
                    help="detections kept per image at validation")
    ap.add_argument("--patience", type=int, default=0,
                    help="early-stop patience; 0 disables (default: run the "
                         "full fixed schedule, which the protocol requires)")
    ap.add_argument("--no-val", action="store_true",
                    help="skip the post-training validation pass")
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch on a slice of the data: proves the pipeline")
    args = ap.parse_args()

    data = args.data.resolve()
    if not data.is_file():
        raise SystemExit(
            f"{data} not found.\n"
            "  Generate it first:\n"
            "    python3 make_tiles.py --splits train val")

    project = (args.project or (B.CKPT_DIR / "yolo")).resolve()
    stem = Path(args.model).stem
    name = args.name or f"{stem}_{data.parent.name}_seed{args.seed}"
    if args.smoke and not args.name:
        name += "_smoke"
    run_dir = project / name
    last = run_dir / "weights" / "last.pt"

    B.set_seed(args.seed)

    epochs, batch, workers, fraction = args.epochs, args.batch, args.workers, 1.0
    if args.smoke:
        epochs, batch, workers, fraction = 1, min(4, args.batch), 2, 0.02
        print("[smoke] 1 epoch on 2% of the tiles -- pipeline check, not a result")

    resuming = False
    if args.resume:
        if last.is_file():
            resuming = True
            print(f"[resume] {last}")
            print("[resume] epochs/imgsz/batch come from the checkpoint, "
                  "not from this command line")
        else:
            print(f"[resume] no checkpoint at {last}; starting a fresh run")

    print(f"data     {data}")
    print(f"run dir  {run_dir}")
    print(f"model    {args.model}   device {args.device}   seed {args.seed}")

    model = YOLO(str(last) if resuming else args.model)
    log_path = (args.log_dir or B.LOG_DIR) / f"train_yolo_{name}_log.jsonl"
    model.add_callback("on_train_epoch_end", make_epoch_logger(log_path))
    print(f"epoch log {log_path}")

    t0 = time.perf_counter()
    if resuming:
        # Ultralytics repopulates every training arg from the checkpoint.
        model.train(resume=True)
    else:
        model.train(
            data=str(data),
            epochs=epochs,
            imgsz=args.imgsz,
            batch=batch,
            lr0=args.lr0,
            lrf=args.lrf,
            warmup_epochs=args.warmup_epochs,
            optimizer=args.optimizer,
            workers=workers,
            device=args.device,
            seed=args.seed,
            project=str(project),
            name=name,
            exist_ok=True,       # stable dir, so --resume can find it again
            patience=args.patience if args.patience else epochs + 1,
            save_period=1,      # save every epoch: weights/epoch1.pt, epoch2.pt, ...
            fraction=fraction,
            deterministic=True,
            val=True,
            plots=True,
        )
    train_seconds = time.perf_counter() - t0

    best = run_dir / "weights" / "best.pt"
    weights = best if best.is_file() else last

    results = None
    val_seconds = 0.0
    eval_model = model
    if not args.no_val:
        print(f"\n[val] {weights}  max_det={args.max_det}")
        t1 = time.perf_counter()
        eval_model = YOLO(str(weights)) if weights.is_file() else model
        results = eval_model.val(
            data=str(data),
            imgsz=args.imgsz,
            batch=batch,
            device=args.device,
            max_det=args.max_det,
            split="val",
            project=str(project),
            name=f"{name}_val",
            exist_ok=True,
            plots=True,
        )
        val_seconds = time.perf_counter() - t1

    names_map = None
    try:
        names_map = {int(k): str(v) for k, v in dict(eval_model.names).items()}
    except Exception:
        pass

    manifest = {
        "script": "train_yolo.py",
        "run": name,
        "args": {k: (str(v) if isinstance(v, Path) else v)
                 for k, v in vars(args).items()},
        "effective": {"epochs": epochs, "batch": batch, "workers": workers,
                      "fraction": fraction, "resumed": resuming},
        "data_yaml": str(data),
        "tiles_dir": str(data.parent),
        "run_dir": str(run_dir),
        "weights": str(weights),
        "classes": names_map,
        "max_det": args.max_det,
        "metrics": (metrics_dict(results, names_map)
                    if results is not None else None),
        "train_seconds": train_seconds,
        "val_seconds": val_seconds,
        "smoke": args.smoke,
    }
    mp = B.write_manifest(f"train_yolo_{name}", manifest)

    print()
    m = manifest["metrics"] or {}
    for key, label in (("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"),
                       ("precision", "precision"), ("recall", "recall")):
        if m.get(key) is not None:
            print(f"  {label:<11}{m[key]:.4f}")
    for k, v in (m.get("per_class_mAP50-95") or {}).items():
        print(f"    {k:<18}{v:.4f}")
    print(f"\nweights   {weights}")
    print(f"manifest  {mp}")
    print(f"train     {train_seconds / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
