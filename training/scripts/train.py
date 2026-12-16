#!/usr/bin/env python3
"""Train a torchvision detector family on VisDrone-DET tiles under the fixed protocol."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import _bootstrap as B

B.require("torch", "pip install torch")
B.require("torchvision",
          "pip install torchvision   # detection backbones + pretrained weights")
B.require("PIL", "pip install pillow")

import torch  # noqa: E402
import torchvision  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from uavdet.adapters.visdrone import VISDRONE_CLASSES  # noqa: E402

NUM_CLASSES = len(VISDRONE_CLASSES) + 1  # + background


# Dataset
class VisDroneTiles(Dataset):
    """VisDrone split served as fixed-size tiles; empty tiles kept at
    ``empty_keep_prob`` (protocol choice, recorded in the manifest)."""

    def __init__(self, root: Path, tile: int = 640, overlap: float = 0.2,
                 empty_keep_prob: float = 0.1, seed: int = 0,
                 limit_images: int | None = None):
        from PIL import Image  # noqa: F401

        from uavdet.adapters.visdrone import parse_visdrone_annotation

        self.root = Path(root)
        self.tile = tile
        self._parse = parse_visdrone_annotation
        img_dir = self.root / "images"
        self.paths = sorted(p for p in img_dir.iterdir()
                            if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if limit_images:
            self.paths = self.paths[:limit_images]

        rng = np.random.default_rng(seed)
        step = max(1, int(round(tile * (1.0 - overlap))))
        self.index: list[tuple[int, int, int]] = []

        for i, p in enumerate(self.paths):
            with Image.open(p) as im:
                w, h = im.size
            boxes, _, _ = self._load_ann(p, w, h)
            cx = (boxes[:, 0] + boxes[:, 2]) / 2 if len(boxes) else np.zeros(0)
            cy = (boxes[:, 1] + boxes[:, 3]) / 2 if len(boxes) else np.zeros(0)

            xs = list(range(0, max(1, w - tile + 1), step)) or [0]
            ys = list(range(0, max(1, h - tile + 1), step)) or [0]
            if xs[-1] + tile < w:
                xs.append(max(0, w - tile))
            if ys[-1] + tile < h:
                ys.append(max(0, h - tile))

            for y in ys:
                for x in xs:
                    has = bool(len(cx)) and bool(
                        ((cx >= x) & (cx < x + tile)
                         & (cy >= y) & (cy < y + tile)).any())
                    if has or rng.random() < empty_keep_prob:
                        self.index.append((i, x, y))

        self.n_images = len(self.paths)

    def _load_ann(self, path: Path, w: int, h: int):
        ann = self.root / "annotations" / (path.stem + ".txt")
        boxes, labels, ignore = [], [], []
        if ann.exists():
            for o in self._parse(ann):
                x1, y1, x2, y2 = o.box_xyxy
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(w), x2), min(float(h), y2)
                if x2 - x1 <= 1 or y2 - y1 <= 1:
                    continue
                if o.ignored:
                    ignore.append((x1, y1, x2, y2))
                else:
                    boxes.append((x1, y1, x2, y2))
                    labels.append(o.category)  # 1..10, 0 stays background
        return (np.asarray(boxes, np.float64).reshape(-1, 4),
                np.asarray(labels, np.int64),
                np.asarray(ignore, np.float64).reshape(-1, 4))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, k: int):
        from PIL import Image

        i, x, y = self.index[k]
        p = self.paths[i]
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            crop = np.asarray(im.crop((x, y, x + self.tile, y + self.tile)))

        boxes, labels, _ = self._load_ann(p, w, h)
        if len(boxes):
            b = boxes - np.array([x, y, x, y], dtype=np.float64)
            b[:, 0::2] = b[:, 0::2].clip(0, self.tile)
            b[:, 1::2] = b[:, 1::2].clip(0, self.tile)
            keep = (b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)
            b, labels = b[keep], labels[keep]
        else:
            b = np.zeros((0, 4))

        img = torch.from_numpy(crop.copy()).permute(2, 0, 1).float() / 255.0
        target = {
            "boxes": torch.as_tensor(b, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.as_tensor(labels, dtype=torch.int64).reshape(-1),
            "image_id": torch.tensor([k]),
        }
        return img, target


def collate(batch):
    return tuple(zip(*batch))


# Model
def build_model(arch: str, num_classes: int = NUM_CLASSES,
                pretrained: bool = True, min_size: int = 640,
                max_size: int = 640):
    """Anchor sizes are deliberately NOT retuned: tuning anchors for tiny
    objects is a large win and would confound the comparison."""
    w = "DEFAULT" if pretrained else None
    kw = dict(num_classes=num_classes, weights=None,
              weights_backbone=w, min_size=min_size, max_size=max_size)

    if arch == "fasterrcnn":
        return torchvision.models.detection.fasterrcnn_resnet50_fpn(**kw)
    if arch == "retinanet":
        return torchvision.models.detection.retinanet_resnet50_fpn(**kw)
    if arch == "fcos":
        return torchvision.models.detection.fcos_resnet50_fpn(**kw)
    raise SystemExit(f"unknown arch: {arch}")


# Train
def train_one_epoch(model, loader, optimizer, device, epoch, log_every=50,
                    scaler=None, max_norm=0.0):
    model.train()
    running, n = 0.0, 0
    t0 = time.perf_counter()

    for it, (imgs, targets) in enumerate(loader):
        imgs = [i.to(device) for i in imgs]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        with torch.autocast(device_type=device.split(":")[0],
                            enabled=scaler is not None):
            losses = model(imgs, targets)
            loss = sum(losses.values())

        if not math.isfinite(float(loss)):
            print(f"  [warn] non-finite loss at iter {it}; skipping batch")
            optimizer.zero_grad(set_to_none=True)
            continue

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            if max_norm:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        running += float(loss)
        n += 1
        if it % log_every == 0:
            rate = (it + 1) / (time.perf_counter() - t0)
            print(f"  epoch {epoch} it {it}/{len(loader)} "
                  f"loss {running / max(1, n):.4f} {rate:.2f} it/s")

    return {"loss": running / max(1, n),
            "iters": n,
            "seconds": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="fasterrcnn",
                    choices=["fasterrcnn", "retinanet", "fcos"])
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--split-dir", default="VisDrone2019-DET-train")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--empty-keep-prob", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", action="store_true", help="mixed precision (cuda)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--profile", type=int, default=0, metavar="N",
                    help="time N iterations after warmup, print a projected\n"
                         "training time, and exit without training")
    ap.add_argument("--smoke", action="store_true",
                    help="20 images, 1 epoch: proves the pipeline runs")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else 0
    epochs = args.epochs or 12
    batch = args.batch_size or 4
    if args.smoke:
        epochs, batch = 1, 2

    B.set_seed(seed)
    device = B.pick_device(args.device)
    print(f"device: {device}   seed: {seed}   arch: {args.arch}")
    if device == "cpu":
        print("[warn] CPU training on VisDrone is impractical; use --smoke "
              "only to verify the pipeline.")

    root = args.data_dir / args.split_dir
    if not root.is_dir():
        raise SystemExit(f"{root} not found -> scripts/download_visdrone.py")

    print("indexing tiles...")
    ds = VisDroneTiles(root, tile=args.tile, overlap=args.overlap,
                       empty_keep_prob=args.empty_keep_prob, seed=seed,
                       limit_images=20 if args.smoke else None)
    print(f"  {ds.n_images} images -> {len(ds)} tiles")

    loader = DataLoader(ds, batch_size=batch, shuffle=True,
                        num_workers=0 if args.smoke else args.workers,
                        collate_fn=collate, pin_memory=(device == "cuda"))

    model = build_model(args.arch, pretrained=not args.no_pretrained,
                        min_size=args.tile, max_size=args.tile).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler() if (args.amp and device == "cuda") else None

    run = f"{args.arch}_visdrone_tile{args.tile}_seed{seed}"
    out = args.out or (B.CKPT_DIR / f"{run}.pth")
    out.parent.mkdir(parents=True, exist_ok=True)
    B.LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.profile:
        # Measure on the real pipeline; data loading is often the bottleneck.
        model.train()
        it = iter(loader)
        warmup, timed = 5, args.profile
        for k in range(warmup + timed):
            if k == warmup:
                if device == "cuda":
                    torch.cuda.synchronize()
                t_start = time.perf_counter()
            try:
                imgs, targets = next(it)
            except StopIteration:
                it = iter(loader); imgs, targets = next(it)
            imgs = [i.to(device) for i in imgs]
            targets = [{k2: v.to(device) for k2, v in t.items()} for t in targets]
            with torch.autocast(device_type=device.split(":")[0],
                                enabled=scaler is not None):
                loss = sum(model(imgs, targets).values())
            optimizer.zero_grad(set_to_none=True)
            (scaler.scale(loss).backward() if scaler else loss.backward())
            if scaler:
                scaler.step(optimizer); scaler.update()
            else:
                optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t_start
        ips = timed * batch / dt
        per_epoch = len(ds) / ips
        print()
        print(f"  measured        {ips:7.1f} img/s   ({dt/timed*1000:.0f} ms/iter, "
              f"batch {batch}, amp={scaler is not None})")
        print(f"  tiles in split  {len(ds):7,}")
        print(f"  per epoch       {per_epoch/60:7.1f} min")
        print(f"  {epochs} epochs      {per_epoch*epochs/3600:7.2f} h   <- one run")
        for n_runs, label in ((3, "3 seeds"), (9, "3 arch x 3 seeds"),
                              (18, "3 arch x 3 seeds x 2 datasets")):
            print(f"  x{n_runs:<3}            {per_epoch*epochs*n_runs/3600:7.1f} h   {label}")
        if device == "cuda":
            print(f"  peak GPU mem    {torch.cuda.max_memory_allocated()/2**30:7.1f} GiB")
        return 0

    history = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        stats = train_one_epoch(model, loader, optimizer, device, ep,
                                scaler=scaler)
        sched.step()
        stats["epoch"] = ep
        stats["lr"] = sched.get_last_lr()[0]
        history.append(stats)
        print(f"epoch {ep}: loss {stats['loss']:.4f} "
              f"({stats['seconds']:.0f}s)")
        torch.save({"arch": args.arch, "num_classes": NUM_CLASSES,
                    "tile": args.tile, "seed": seed, "epoch": ep,
                    "model": model.state_dict()}, out)

    manifest = {
        "run": run,
        "arch": args.arch,
        "device": device,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "tile": args.tile,
        "overlap": args.overlap,
        "empty_keep_prob": args.empty_keep_prob,
        "pretrained_backbone": not args.no_pretrained,
        "images": ds.n_images,
        "tiles": len(ds),
        "smoke": args.smoke,
        "history": history,
        "total_seconds": time.perf_counter() - t0,
        "checkpoint": str(out),
    }
    mp = B.write_manifest(f"train_{run}", manifest)
    print(f"\ncheckpoint {out}")
    print(f"manifest   {mp}")
    print("\nnext: scripts/evaluate_tiling.py --checkpoint "
          f"{out.relative_to(B.TRAINING_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
