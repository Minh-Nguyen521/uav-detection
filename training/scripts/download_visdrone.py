#!/usr/bin/env python3
"""Fetch VisDrone-DET2019 splits (train/val/test-dev) into training/data/."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import _bootstrap as B

# Mirrors tried in order (Ultralytics asset + older yolov5 release mirror).
MIRRORS = [
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/{name}.zip",
    "https://github.com/ultralytics/yolov5/releases/download/v1.0/{name}.zip",
]

SPLITS = {
    "train": ("VisDrone2019-DET-train", 6471),
    "val": ("VisDrone2019-DET-val", 548),
    "test-dev": ("VisDrone2019-DET-test-dev", 1610),
}

MANUAL = """
Automatic download failed. Get the archives manually:

  official page : http://aiskyeye.com/download/object-detection-2/
  mirror        : https://github.com/VisDrone/VisDrone-Dataset

Place the extracted directories here, keeping their original names:

  {data}/VisDrone2019-DET-train/{{images,annotations}}
  {data}/VisDrone2019-DET-val/{{images,annotations}}
  {data}/VisDrone2019-DET-test-dev/{{images,annotations}}

then re-run with --verify-only.
"""


def _progress(done: int, total: int, label: str) -> None:
    if total <= 0:
        sys.stdout.write(f"\r  {label}: {done / 2**20:.0f} MiB")
    else:
        pct = 100.0 * done / total
        sys.stdout.write(
            f"\r  {label}: {pct:5.1f}%  {done / 2**20:.0f}/{total / 2**20:.0f} MiB"
        )
    sys.stdout.flush()


def head_ok(url: str, timeout: int = 20) -> tuple[bool, int, str]:
    """HEAD a mirror without downloading it."""
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return True, int(r.headers.get("Content-Length") or 0), ""
    except urllib.error.HTTPError as e:
        return False, 0, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return False, 0, type(e).__name__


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


def verify(split_dir: Path, expected: int) -> bool:
    img_dir = split_dir / "images"
    ann_dir = split_dir / "annotations"
    if not img_dir.is_dir():
        print(f"  [FAIL] {split_dir.name}: no images/ directory")
        return False
    n_img = sum(1 for p in img_dir.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n_ann = sum(1 for p in ann_dir.glob("*.txt")) if ann_dir.is_dir() else 0
    ok = n_img == expected
    tag = "ok" if ok else "MISMATCH"
    print(f"  [{tag}] {split_dir.name}: {n_img} images "
          f"(expected {expected}), {n_ann} annotation files")
    if ann_dir.is_dir() and n_ann and n_ann != n_img:
        print("         note: annotation count differs from image count; "
              "test-dev is fine, but check train/val")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test-dev"],
                    choices=sorted(SPLITS))
    ap.add_argument("--data-dir", type=Path, default=B.DATA_DIR)
    ap.add_argument("--check-urls", action="store_true",
                    help="HEAD every mirror and exit; downloads nothing")
    ap.add_argument("--verify-only", action="store_true",
                    help="only check already-extracted splits")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()

    data = args.data_dir
    data.mkdir(parents=True, exist_ok=True)

    if args.check_urls:
        print("checking mirrors (no download)")
        for split in args.splits:
            name, _ = SPLITS[split]
            for tpl in MIRRORS:
                url = tpl.format(name=name)
                ok, size, err = head_ok(url)
                mark = "ok " if ok else "BAD"
                extra = f"{size / 2**20:.0f} MiB" if ok and size else err
                print(f"  [{mark}] {extra:>10}  {url}")
        return 0

    if args.verify_only:
        print("verifying extracted splits")
        allok = all(verify(data / SPLITS[s][0], SPLITS[s][1])
                    for s in args.splits)
        return 0 if allok else 1

    failed = []
    for split in args.splits:
        name, expected = SPLITS[split]
        out_dir = data / name
        if out_dir.is_dir():
            print(f"{name}: already extracted")
            verify(out_dir, expected)
            continue

        zip_path = data / f"{name}.zip"
        if not zip_path.exists():
            print(f"{name}: downloading")
            got = False
            for tpl in MIRRORS:
                url = tpl.format(name=name)
                print(f"  {url}")
                if download(url, zip_path, name):
                    got = True
                    break
            if not got:
                failed.append(split)
                continue

        print(f"{name}: extracting")
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(data)
        except zipfile.BadZipFile:
            print("  [FAIL] corrupt archive; delete it and retry")
            failed.append(split)
            continue
        if not args.keep_zip:
            zip_path.unlink(missing_ok=True)
        verify(out_dir, expected)

    if failed:
        print(MANUAL.format(data=data))
        return 1

    print("\nnext: scripts/prepare_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
