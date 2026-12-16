#!/usr/bin/env python3
"""Report accelerator and installed detection stacks before downloading anything."""

from __future__ import annotations

import importlib
import platform
import shutil
import sys

import _bootstrap as B

OPTIONAL = [
    ("numpy", "core, required by uavdet"),
    ("scipy", "density smoothing in uavdet"),
    ("PIL", "image IO (Pillow)"),
    ("torch", "training"),
    ("torchvision", "detection backbones + pretrained weights"),
    ("pycocotools", "reference COCO eval (uavdet has its own fallback)"),
    ("ultralytics", "alternative one-stage backbone"),
    ("matplotlib", "plots"),
]


def _version(mod) -> str:
    for attr in ("__version__", "VERSION", "version"):
        v = getattr(mod, attr, None)
        if isinstance(v, str):
            return v
    return "?"


def main() -> int:
    print("=" * 62)
    print("environment")
    print("=" * 62)
    print(f"  python      {sys.version.split()[0]}")
    print(f"  platform    {platform.platform()}")
    print(f"  machine     {platform.machine()}")
    print(f"  repo root   {B.REPO_ROOT}")

    print("\npackages")
    missing = []
    for name, why in OPTIONAL:
        try:
            mod = importlib.import_module(name)
            print(f"  [ok]      {name:<14} {_version(mod):<12} {why}")
        except ImportError:
            print(f"  [MISSING] {name:<14} {'':<12} {why}")
            missing.append(name)

    print("\naccelerator")
    try:
        import torch

        dev = B.pick_device()
        print(f"  torch sees: cuda={torch.cuda.is_available()}", end="")
        mps = getattr(torch.backends, "mps", None)
        print(f"  mps={bool(mps and mps.is_available())}")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                print(f"    cuda:{i}  {p.name}  {p.total_memory / 2**30:.1f} GiB")
        print(f"  selected:   {dev}")
        if dev == "cpu":
            print("  [warn] CPU only: training a real detector on VisDrone is")
            print("         impractical here. Use a lab GPU or Colab, or keep")
            print("         working with the mock detector in uavdet/.")
        elif dev == "mps":
            print("  [note] Apple MPS: torchvision detection models mostly work")
            print("         but some ops fall back to CPU. Expect slow training.")
    except ImportError:
        print("  torch not installed")

    print("\ndisk")
    for d in (B.DATA_DIR, B.CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(d).free / 2**30
        print(f"  {str(d.relative_to(B.REPO_ROOT)):<34} {free:6.1f} GiB free")
    print("  VisDrone-DET needs ~2.5 GiB zipped, ~3.5 GiB extracted.")

    print("\ndatasets present")
    any_data = False
    for p in sorted(B.DATA_DIR.glob("*")):
        if p.name == ".gitkeep":
            continue
        any_data = True
        kind = "dir" if p.is_dir() else f"{p.stat().st_size / 2**20:.0f} MiB"
        print(f"  {p.name:<40} {kind}")
    if not any_data:
        print("  (none)  ->  scripts/download_visdrone.py")


    if missing:
        print("\nto install what is missing:")
        print(f"  pip install -r {B.TRAINING_DIR / 'requirements.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
