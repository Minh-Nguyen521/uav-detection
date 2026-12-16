#!/usr/bin/env python3
"""Fetch AI-TOD-v2 and DOTA-v1.0 datasets into training/data/."""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import _bootstrap as B

# AI-TOD-v2 is OneDrive-hosted; mirrors are tried in order, manual
# instructions printed if all fail.
AITOD_MIRRORS = [
    # HuggingFace community copies; gate-check with --check-urls before
    # trusting; these move around.
    "https://huggingface.co/datasets/Ryan-li-lm/ai-tod-v2/resolve/main/aitod_v2.zip",
]

# DOTA-v1.0 mirrors.
DOTA_MIRRORS = [
    # train images
    "https://download.openmmlab.com/dataset/detection/dota/DOTA-v1.0_train.zip",
    # val images
    "https://download.openmmlab.com/dataset/detection/dota/DOTA-v1.0_val.zip",
    # annotations (train + val, oriented labels)
    "https://download.openmmlab.com/dataset/detection/dota/DOTA-v1.0_label.zip",
]

AITOD_MANUAL = """
AI-TOD-v2 automatic download failed (OneDrive hosting needs a browser).

  official repo : https://github.com/ygtxr1997/ai2-tod
  download page : see the repo README (OneDrive links for train/val images
                  and annotations, COCO json format)

Download the archives, then place the extracted directories here:

  {data}/AI-TOD-v2/images/train/
  {data}/AI-TOD-v2/images/val/
  {data}/AI-TOD-v2/annotations/  (instances_train.json, instances_val.json)

then re-run with --verify-only.
"""

DOTA_MANUAL = """
DOTA automatic download failed.

DOTA-v1.0 is distributed via Google Drive folders (the official channel):

  official page : https://captain-whu.github.io/DOTA/dataset.html
  train (GDrive): https://drive.google.com/drive/folders/1gmeE3D7R62UAtuIFOB9j2M5cUPTwtsxK
  val   (GDrive): https://drive.google.com/drive/folders/1n5w45suVOyaqY84hltJhIZdtVFD9B224

Download the folders (train + val; the label annotations are inside), then
place the extracted directories here:

  {data}/DOTA/train/images/
  {data}/DOTA/val/images/
  {data}/DOTA/label/

Google Drive folders can be fetched from the CLI with gdown:

  pip install gdown
  gdown --folder "https://drive.google.com/drive/folders/1gmeE3D7R62UAtuIFOB9j2M5cUPTwtsxK" -O {data}/DOTA/train_raw
  gdown --folder "https://drive.google.com/drive/folders/1n5w45suVOyaqY84hltJhIZdtVFD9B224" -O {data}/DOTA/val_raw

then re-run with --verify-only.
"""

# Rough sanity-check counts (lower bounds, printed as warnings only).
EXPECTED = {
    ("aitod", "train"): 10000,
    ("aitod", "val"): 2000,
    ("dota", "train"): 1411,
    ("dota", "val"): 458,
}


def _progress(done: int, total: int, label: str) -> None:
    if total <= 0:
        sys.stdout.write(f"\r  {label}: {done / 2**20:.0f} MiB")
    else:
        sys.stdout.write(
            f"\r  {label}: {100.0 * done / total:5.1f}%  "
            f"{done / 2**20:.0f}/{total / 2**20:.0f} MiB")
    sys.stdout.flush()


def head_ok(url: str, timeout: int = 20) -> tuple[bool, int]:
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return True, int(r.headers.get("Content-Length") or 0)
    except Exception:  # noqa: BLE001
        return False, 0


def download(url: str, dest: Path, label: str) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "uavdet/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                _progress(done, total, label)
        print()
        tmp.rename(dest)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"\n  failed: {type(e).__name__}: {e}")
        tmp.unlink(missing_ok=True)
        return False


def extract(archive: Path, into: Path) -> None:
    into.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)
    elif archive.suffixes[-2:] == [".tar", ".gz"] or archive.suffix == ".tgz":
        with tarfile.open(archive) as t:
            t.extractall(into, filter="data")
    else:
        raise ValueError(f"cannot extract {archive.name}")


def _count_images(root: Path) -> int:
    return sum(1 for p in root.rglob("*")
              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
              and p.is_file())


def verify_aitod(data: Path) -> bool:
    root = data / "AI-TOD-v2"
    ok = True
    for split in ("train", "val"):
        img_dir = root / "images" / split
        if not img_dir.is_dir() and not (root / split / "images").is_dir():
            print(f"  [FAIL] AI-TOD-v2 {split}: no images dir")
            ok = False
            continue
        d = img_dir if img_dir.is_dir() else root / split / "images"
        n = _count_images(d)
        exp = EXPECTED[("aitod", split)]
        tag = "ok" if n >= exp * 0.9 else "LOW?"
        if n < exp * 0.9:
            ok = False
        print(f"  [{tag}] AI-TOD-v2 {split}: {n} images (expect ~{exp})")
    ann = root / "annotations"
    if ann.is_dir():
        n_json = sum(1 for p in ann.glob("*.json"))
        print(f"  [{'ok' if n_json else 'FAIL'}] annotations: {n_json} json files")
        ok = ok and bool(n_json)
    return ok


def verify_dota(data: Path) -> bool:
    root = data / "DOTA"
    ok = True
    for split in ("train", "val"):
        d = root / split / "images"
        if not d.is_dir():
            print(f"  [FAIL] DOTA {split}: {root / split} not found")
            ok = False
            continue
        n = _count_images(d)
        exp = EXPECTED[("dota", split)]
        tag = "ok" if n >= exp * 0.9 else "LOW?"
        if n < exp * 0.9:
            ok = False
        print(f"  [{tag}] DOTA {split}: {n} images (expect ~{exp})")
    return ok


def fetch_aitod(data: Path, keep_zip: bool) -> bool:
    root = data / "AI-TOD-v2"
    if verify_aitod(data):
        print("AI-TOD-v2 already present, skipping")
        return True
    dest = data / "aitod_v2.zip"
    for url in AITOD_MIRRORS:
        ok, size = head_ok(url)
        if not ok:
            print(f"  mirror unreachable: {url}")
            continue
        print(f"downloading {url} ({size / 2**20:.0f} MiB)")
        if download(url, dest, "AI-TOD-v2"):
            print("extracting...")
            extract(dest, root)
            if not keep_zip:
                dest.unlink()
            return verify_aitod(data)
    print(AITOD_MANUAL.format(data=data))
    return False


def fetch_dota(data: Path, keep_zip: bool) -> bool:
    root = data / "DOTA"
    if verify_dota(data):
        print("DOTA already present, skipping")
        return True
    all_ok = True
    for url in DOTA_MIRRORS:
        name = url.rsplit("/", 1)[-1]
        dest = data / name
        ok, size = head_ok(url)
        if not ok:
            print(f"  mirror unreachable: {url}")
            all_ok = False
            continue
        print(f"downloading {url} ({size / 2**20:.0f} MiB)")
        if not download(url, dest, name):
            all_ok = False
            continue
        print("extracting...")
        extract(dest, root)
        if not keep_zip:
            dest.unlink()
    ok = verify_dota(data)
    if not ok and not all_ok:
        print(DOTA_MANUAL.format(data=data))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["aitod", "dota"],
                    choices=["aitod", "dota"])
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--check-urls", action="store_true",
                    help="HEAD every mirror and exit; downloads nothing")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()

    data = args.data_dir
    data.mkdir(parents=True, exist_ok=True)

    if args.check_urls:
        print("checking mirrors (no download)")
        for tag, urls in (("AI-TOD-v2", AITOD_MIRRORS), ("DOTA", DOTA_MIRRORS)):
            for url in urls:
                ok, size = head_ok(url)
                mark = "ok " if ok else "BAD"
                extra = f"{size / 2**20:.0f} MiB" if ok and size else ""
                print(f"  [{mark}] {extra:>9}  {url}")
        return 0

    if args.verify_only:
        ok = True
        if "aitod" in args.datasets:
            ok &= verify_aitod(data)
        if "dota" in args.datasets:
            ok &= verify_dota(data)
        return 0 if ok else 1

    ok = True
    if "aitod" in args.datasets:
        ok &= fetch_aitod(data, args.keep_zip)
    if "dota" in args.datasets:
        ok &= fetch_dota(data, args.keep_zip)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
