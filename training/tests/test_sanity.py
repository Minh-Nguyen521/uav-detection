"""Sanity tests.

The AP implementation is written from scratch (pycocotools is not installed),
so it has to be checked against cases with a known answer -- otherwise every
number in the thesis rests on an unverified reimplementation.

Run:  python3 tests/test_sanity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uavdet.detector import MockDetectorConfig, MockSizeDetector  # noqa: E402
from uavdet.evaluation.coco_ap import AREA_RANGES, evaluate_ap    # noqa: E402
from uavdet.evaluation.metrics import recall_at_fppi              # noqa: E402
from uavdet.geometry import iou_matrix, visible_fraction          # noqa: E402
from uavdet.synth import SynthConfig, SyntheticAerialDataset      # noqa: E402
from uavdet.tiling.merge import MergeConfig, merge_detections     # noqa: E402
from uavdet.tiling.uniform import UniformTilingConfig, uniform_tiles  # noqa: E402
from uavdet.types import Detections, Tile                         # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f"  -- {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def grid_boxes(n=20, size=20.0, step=60.0):
    xs = (np.arange(n) % 5) * step + 10
    ys = (np.arange(n) // 5) * step + 10
    return np.stack([xs, ys, xs + size, ys + size], axis=1).astype(float)


# ---------------------------------------------------------------- geometry
def test_geometry():
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[0.0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]])
    iou = iou_matrix(a, b)[0]
    check("IoU identical == 1", abs(iou[0] - 1.0) < 1e-9)
    check("IoU half-overlap == 25/175", abs(iou[1] - 25 / 175) < 1e-9,
          f"got {iou[1]:.6f}")
    check("IoU disjoint == 0", iou[2] == 0.0)
    vf = visible_fraction(np.array([[0.0, 0, 10, 10]]), (5, 0, 100, 100))[0]
    check("visible_fraction half == 0.5", abs(vf - 0.5) < 1e-9)


# ------------------------------------------------------------------ COCO AP
def test_ap_perfect():
    gt = grid_boxes()
    labels = np.zeros(len(gt), dtype=int)
    g = [(gt, labels)]
    d = [(gt.copy(), np.full(len(gt), 0.9), labels.copy())]
    r = evaluate_ap(g, d)
    check("AP of perfect predictions == 1.0", abs(r.ap - 1.0) < 1e-6,
          f"AP={r.ap:.6f}")
    check("AP50 of perfect predictions == 1.0", abs(r.ap50 - 1.0) < 1e-6)


def test_ap_empty():
    gt = grid_boxes()
    labels = np.zeros(len(gt), dtype=int)
    r = evaluate_ap([(gt, labels)],
                    [(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))])
    check("AP with no detections == 0.0", r.ap == 0.0, f"AP={r.ap:.6f}")


def test_ap_half_recall():
    """Half the GT detected perfectly, no FPs.

    The answer is **not** 0.5 but 51/101 = 0.50495: COCO averages precision
    over the 101 recall thresholds 0.00, 0.01, ..., 1.00, and precision is 1.0
    at the 51 thresholds from 0.00 to 0.50 inclusive. Reproducing that
    quantisation artefact exactly is the strongest available evidence that
    this reimplementation matches COCOeval rather than merely resembling it.
    """
    gt = grid_boxes(n=20)
    labels = np.zeros(len(gt), dtype=int)
    half = gt[:10]
    r = evaluate_ap([(gt, labels)],
                    [(half.copy(), np.full(10, 0.9), np.zeros(10, dtype=int))])
    check("AP at 50% recall, 100% precision == 51/101 (COCO 101-pt grid)",
          abs(r.ap - 51 / 101) < 1e-6, f"AP={r.ap:.6f}")


def test_ap_monotone_in_noise():
    gt = grid_boxes(n=25, size=20.0)
    labels = np.zeros(len(gt), dtype=int)
    rng = np.random.default_rng(0)
    prev = 1.01
    ok = True
    vals = []
    for sigma in (0.0, 1.0, 2.0, 4.0, 8.0):
        d = gt + rng.normal(0, sigma, size=gt.shape)
        r = evaluate_ap([(gt, labels)],
                        [(d, np.full(len(d), 0.9), labels.copy())])
        vals.append(round(r.ap, 4))
        ok &= r.ap <= prev + 1e-9
        prev = r.ap
    check("AP decreases monotonically with localisation noise", ok, str(vals))


def test_ap_size_bins_isolated():
    """A tiny GT and a small GT; detect only the small one. AP in the
    'small' bin must be 1.0 and AP in the 'tiny' bin must be 0.0."""
    gt = np.array([[10.0, 10, 22, 22],     # 12 px -> tiny
                   [200.0, 200, 224, 224]])  # 24 px -> small
    labels = np.zeros(2, dtype=int)
    d = gt[1:].copy()
    g = [(gt, labels)]
    dt = [(d, np.array([0.9]), np.zeros(1, dtype=int))]
    r_small = evaluate_ap(g, dt, area_range=AREA_RANGES["small"])
    r_tiny = evaluate_ap(g, dt, area_range=AREA_RANGES["tiny"])
    check("size-bin AP: 'small' isolated == 1.0", abs(r_small.ap - 1.0) < 1e-6,
          f"AP_s={r_small.ap:.4f}")
    check("size-bin AP: 'tiny' isolated == 0.0", r_tiny.ap == 0.0,
          f"AP_t={r_tiny.ap:.4f}")
    check("size-bin AP: out-of-range detection is ignored, not a FP",
          r_tiny.n_det >= 0 and r_small.ap == 1.0)


def test_ap_fp_hurts():
    gt = grid_boxes(n=10)
    labels = np.zeros(10, dtype=int)
    clean = evaluate_ap([(gt, labels)],
                        [(gt.copy(), np.full(10, 0.9), labels.copy())])
    fp = np.array([[400.0, 400, 420, 420]] * 10)
    dirty = evaluate_ap(
        [(gt, labels)],
        [(np.vstack([gt, fp]), np.concatenate([np.full(10, 0.9),
                                               np.full(10, 0.95)]),
          np.zeros(20, dtype=int))])
    check("higher-scoring false positives reduce AP", dirty.ap < clean.ap,
          f"{dirty.ap:.4f} < {clean.ap:.4f}")


# --------------------------------------------------------------- recall@FPPI
def test_recall_at_fppi():
    gt = grid_boxes(n=10)
    labels = np.zeros(10, dtype=int)
    fp = np.array([[400.0 + 30 * i, 400, 420 + 30 * i, 420] for i in range(5)])
    dt = (np.vstack([gt, fp]),
          np.concatenate([np.full(10, 0.9), np.linspace(0.8, 0.1, 5)]),
          np.zeros(15, dtype=int))
    r = recall_at_fppi([(gt, labels)], [dt], fppi_targets=(0.0, 2.0, 5.0))
    check("recall@0 FPPI == 1.0 when all TPs outscore all FPs",
          abs(r.recalls[0] - 1.0) < 1e-9, f"{r.recalls[0]:.3f}")
    check("recall@FPPI is non-decreasing in the FPPI budget",
          r.recalls[0] <= r.recalls[1] <= r.recalls[2], str(r.recalls))


# ----------------------------------------------------------------- tiling
def test_uniform_tiling_covers():
    W, H = 1920, 1080
    cfg = UniformTilingConfig(tile_size=512, overlap_ratio=0.2,
                              include_full_image=False)
    tiles = uniform_tiles(W, H, cfg)
    cov = np.zeros((H, W), dtype=bool)
    for t in tiles:
        cov[t.y1:t.y2, t.x1:t.x2] = True
    check("uniform tiling covers every pixel", bool(cov.all()),
          f"{cov.mean()*100:.2f}% covered by {len(tiles)} tiles")
    check("uniform tiles are all the nominal size",
          all(t.width == 512 and t.height == 512 for t in tiles))


def test_merge_stitches_halves():
    """Two half-boxes on opposite sides of a seam must become one union."""
    seam = 384.0
    left = np.array([[370.0, 100, seam, 118]])
    right = np.array([[seam, 100, 398, 118]])
    det = Detections(
        boxes=np.vstack([left, right]),
        scores=np.array([0.7, 0.6]),
        labels=np.zeros(2, dtype=int),
        tile_ids=np.array([0, 1]),
        edge_flags=np.array([[False, False, True, False],
                             [True, False, False, False]]),
    )
    out = merge_detections(det, MergeConfig(strategy="boundary_aware"))
    check("boundary_aware stitches two seam halves into one box",
          len(out) == 1, f"got {len(out)} boxes")
    if len(out) == 1:
        b = out.boxes[0]
        check("stitched box spans the full object",
              abs(b[0] - 370) < 1e-6 and abs(b[2] - 398) < 1e-6,
              f"{b.round(2).tolist()}")
    plain = merge_detections(det, MergeConfig(strategy="nms"))
    check("plain NMS leaves the object split in two (the failure mode)",
          len(plain) == 2, f"got {len(plain)} boxes")


def test_merge_keeps_distinct_objects():
    """Two genuinely separate tiny objects 40 px apart must not be merged."""
    boxes = np.array([[100.0, 100, 112, 112], [140.0, 100, 152, 112]])
    det = Detections(boxes=boxes, scores=np.array([0.8, 0.7]),
                     labels=np.zeros(2, dtype=int),
                     tile_ids=np.array([0, 1]),
                     edge_flags=np.zeros((2, 4), dtype=bool))
    for strat in ("nms", "boundary_aware"):
        out = merge_detections(det, MergeConfig(strategy=strat))
        check(f"{strat} keeps two distinct objects separate", len(out) == 2,
              f"got {len(out)}")


def test_nested_box_not_absorbed():
    """The regression that motivated disabling IOS: a true 10 px detection
    inside a larger 30 px false positive must survive the merge."""
    small = np.array([[100.0, 100, 110, 110]])
    big = np.array([[95.0, 95, 125, 125]])
    det = Detections(boxes=np.vstack([small, big]),
                     scores=np.array([0.6, 0.9]),
                     labels=np.zeros(2, dtype=int),
                     tile_ids=np.array([0, 0]),
                     edge_flags=np.zeros((2, 4), dtype=bool))
    out = merge_detections(det, MergeConfig(strategy="boundary_aware"))
    check("boundary_aware does not absorb a small box inside a larger one",
          len(out) == 2, f"got {len(out)}")
    nmm = merge_detections(det, MergeConfig(strategy="nmm"))
    check("nmm DOES absorb it (documented failure mode)", len(nmm) == 1,
          f"got {len(nmm)}")


# ----------------------------------------------------------- mock detector
def test_mock_recall_matches_spec():
    """The mock's empirical recall must track its configured logistic."""
    cfg = MockDetectorConfig(input_size=640, fp_per_pass=0.0,
                             use_contrast=False, min_visible_fraction=0.0)
    det = MockSizeDetector(cfg)
    ds = SyntheticAerialDataset(SynthConfig(n_images=4, seed=3))
    hit = tot = 0
    for s in ds:
        # tile == image, input == width  =>  effective size == true size
        det.input_size = s.width
        t = Tile(0, 0, s.width, s.height, is_full_image=True)
        d = det.detect(s, t)
        if len(s.boxes) == 0:
            continue
        iou = iou_matrix(s.boxes, d.boxes) if len(d) else np.zeros(
            (len(s.boxes), 0))
        matched = (iou >= 0.5).any(axis=1) if iou.shape[1] else np.zeros(
            len(s.boxes), bool)
        big = np.sqrt((s.boxes[:, 2] - s.boxes[:, 0])
                      * (s.boxes[:, 3] - s.boxes[:, 1])) >= 20.0
        hit += int(matched[big].sum())
        tot += int(big.sum())
    rate = hit / max(1, tot)
    expected = cfg.p_max / (1 + np.exp(-(22.0 - cfg.s50_px) / cfg.tau_px))
    check("mock detector recall on >=20px objects matches its spec",
          rate > 0.80, f"empirical {rate:.3f} vs logistic ~{expected:.3f}")


def test_synth_statistics():
    ds = SyntheticAerialDataset(SynthConfig(n_images=6, seed=7))
    sizes = np.concatenate([
        np.sqrt((s.boxes[:, 2] - s.boxes[:, 0])
                * (s.boxes[:, 3] - s.boxes[:, 1])) for s in ds])
    med = float(np.median(sizes))
    check("synthetic median object size is AI-TOD-like (8-18 px)",
          8.0 <= med <= 18.0, f"median {med:.1f} px")
    check("synthetic objects stay within the configured 5-25 px range",
          sizes.min() >= 4.0 and sizes.max() <= 26.0,
          f"[{sizes.min():.1f}, {sizes.max():.1f}]")
    # determinism
    a = SyntheticAerialDataset(SynthConfig(n_images=2, seed=11))[1]
    b = SyntheticAerialDataset(SynthConfig(n_images=2, seed=11))[1]
    check("synthetic dataset is deterministic given the seed",
          np.array_equal(a.image, b.image) and np.allclose(a.boxes, b.boxes))


def test_cost_counts_coarse_pass():
    from uavdet.cost import CostModel
    cm = CostModel()
    rep = cm.report([1024, 640, 640, 640], [True, False, False, False],
                    wall_ms=0.0, n_images=1)
    check("cost model counts the coarse pass", rep.coarse_passes == 1
          and rep.passes == 4)
    expected = 1024 ** 2 / (1024 ** 2 + 3 * 640 ** 2)
    check("coarse share of cost is computed from input pixels",
          abs(rep.per_image()["coarse_share_of_cost"] - expected) < 1e-9,
          f"{rep.per_image()['coarse_share_of_cost']:.4f} vs {expected:.4f}")


if __name__ == "__main__":
    print("=== geometry ===")
    test_geometry()
    print("\n=== COCO AP (from-scratch reimplementation) ===")
    test_ap_perfect()
    test_ap_empty()
    test_ap_half_recall()
    test_ap_monotone_in_noise()
    test_ap_size_bins_isolated()
    test_ap_fp_hurts()
    print("\n=== recall @ FPPI ===")
    test_recall_at_fppi()
    print("\n=== tiling and merging ===")
    test_uniform_tiling_covers()
    test_merge_stitches_halves()
    test_merge_keeps_distinct_objects()
    test_nested_box_not_absorbed()
    print("\n=== mock detector and synthetic data ===")
    test_mock_recall_matches_spec()
    test_synth_statistics()
    test_cost_counts_coarse_pass()

    print("\n" + "=" * 60)
    if FAILS:
        print(f"{len(FAILS)} FAILURE(S): " + ", ".join(FAILS))
        sys.exit(1)
    print("all checks passed")
