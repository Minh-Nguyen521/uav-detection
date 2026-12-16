import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "main.tex"
RES = ROOT / "training" / "results"


def load(tag):
    """AP/recall per policy from a tiling_*.csv, keyed by lowercase name."""
    out = {}
    p = RES / f"tiling_{tag}.csv"
    if not p.exists():
        return None
    for r in csv.DictReader(open(p)):
        out[r["policy"]] = {
            "AP": float(r["AP"]) * 100,
            "Recall": float(r["recall@IoU50"]) * 100,
            "GF": float(r["GFLOPs/img"]),
            "tiles": float(r["tiles/img"]),
        }
    return out


tex = TEX.read_text()
problems = []


def check(label, tag, policy, field, expected, tol=0.05):
    data = load(tag)
    if data is None:
        problems.append(f"{label}: CSV tiling_{tag}.csv MISSING")
        return
    row = data.get(policy)
    if row is None:
        problems.append(f"{label}: policy '{policy}' not in {tag}")
        return
    if abs(row[field] - expected) > tol:
        problems.append(
            f"{label}: tex says {expected}, CSV {tag}/{policy} = {row[field]:.2f}"
        )


# tab:exp-baseline (self-trained YOLOv8, full test-dev run 2)
vis = load("visdrone_testdev_full")
check("tab:exp-baseline fullframe", "visdrone_testdev_full", "full_frame", "AP", 5.8)
check("tab:exp-baseline u512", "visdrone_testdev_full", "uniform-512", "AP", 18.3)
check("tab:exp-baseline u256", "visdrone_testdev_full", "uniform-256", "AP", 20.5)

# tab:exp-dat rows (density-run results)
check("tab:exp-dat random", "visdrone_testdev_full", "random-6", "AP", 5.7)
check("tab:exp-dat oracle", "visdrone_testdev_full", "oracle-6", "AP", 14.5)
check("tab:exp-dat lean", "visdrone_testdev_full", "DATnet-lean", "AP", 17.4)
check("tab:exp-dat balanced", "visdrone_testdev_full", "DATnet-balanced", "AP", 18.3)
check("tab:exp-dat safe", "visdrone_testdev_full", "DATnet-safe", "AP", 18.4)

# tab:exp-val (full VisDrone-val re-run)
check("tab:exp-val u512 AP", "visdrone_val_full", "uniform-512", "AP", 23.1)
check("tab:exp-val u256 AP", "visdrone_val_full", "uniform-256", "AP", 28.4)
check("tab:exp-val datnet-balanced AP", "visdrone_val_full", "DATnet-balanced", "AP", 23.3)
check("tab:exp-val datnet-safe AP", "visdrone_val_full", "DATnet-safe", "AP", 23.5, tol=0.06)
check("tab:exp-val datnet-lean AP", "visdrone_val_full", "DATnet-lean", "AP", 22.0)

# tab:exp-y9s (YOLOv9s)
y9s = "y9s_dat_full"
check("y9s u512 AP", y9s, "uniform-512", "AP", 25.3)
check("y9s dat-balanced AP", y9s, "DAT-balanced", "AP", 25.3)
check("y9s datnet-balanced AP", y9s, "DATnet-balanced", "AP", 24.5)

# tab:exp-y9s YOLOv9e columns: raw GF from part logs * 192.7/28.7
S = 192.7 / 28.7
for tag, policies in [
    ("full_dronefreak_visdrone_yolov9e", ["full_frame", "uniform-512"]),
    (
        "y9e_dat_part2",
        [
            "DAT-safe(+explore)",
            "DATnet-lean",
            "DATnet-balanced",
            "DATnet-safe",
            "random-6",
            "oracle-6",
        ],
    ),
    ("y9e_uniform256", ["uniform-256"]),
]:
    d = load(tag)
    if d:
        print(f"\n[{tag}]")
        for p, r in sorted(d.items()):
            print(
                f"  {p:22s} AP {r['AP']:5.1f}  R50 {r['Recall']:5.1f}"
                f"  GF(corr) {r['GF'] * S:7.1f}"
            )

# UAVDT
print("\n[uavdt_cross]")
d = load("uavdt_cross")
for p in ["full_frame", "uniform-512", "DAT-balanced", "DATnet-balanced", "random-6"]:
    print(f"  {p:22s} AP {d[p]['AP']:5.1f}  R50 {d[p]['Recall']:5.1f}")
print("\n[uavdt_y9e_rest]")
d = load("uavdt_y9e_rest")
for p, r in sorted(d.items()):
    print(f"  {p:22s} AP {r['AP']:5.1f}  R50 {r['Recall']:5.1f}")

print("\n" + "=" * 60)
if problems:
    print("PROBLEMS FOUND:")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print("All spot-checked numbers agree with CSVs.")
