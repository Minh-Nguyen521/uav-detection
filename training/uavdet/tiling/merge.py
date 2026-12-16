from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..geometry import iou_matrix, ios_matrix
from ..types import Detections, Tile

__all__ = ["MergeConfig", "merge_detections", "tag_edge_flags", "nms"]


@dataclass
class MergeConfig:
    strategy: str = "boundary_aware"   # nms | nmm | boundary_aware
    iou_thresh: float = 0.5
    ios_thresh: float = 0.6
    class_agnostic: bool = False
    score_thresh: float = 0.0
    max_detections: int = 2000

    # boundary_aware only
    edge_margin_px: float = 2.0        # "flush against the edge" tolerance
    stitch_align_ratio: float = 0.55   # required overlap along the shared edge
    stitch_gap_px: float = 3.0         # max gap/overlap across the edge
    stitch_size_ratio: float = 3.0     # reject wildly mismatched fragments
    stitch_require_diff_tile: bool = True
    stitch_score: str = "max"          # max | noisy_or
    # IOS on edge-flagged pairs: measured net loss, kept as an ablation knob.
    use_ios_for_edges: bool = False
    # Score-weighted fusion of near-duplicate boxes (IoU >= fuse_min_iou).
    fuse_boxes: bool = True
    fuse_min_iou: float = 0.72
    # Soft-NMS (Bodla et al.): decay overlapping scores instead of discarding.
    soft_nms: bool = False
    soft_nms_sigma: float = 0.5
    soft_nms_floor: float = 0.02   # scores below this are dropped outright


def tag_edge_flags(det: Detections, tile: Tile, image_w: int, image_h: int,
                   margin: float) -> np.ndarray:
    """For each detection, which sides sit on an *interior* tile edge."""
    n = len(det)
    flags = np.zeros((n, 4), dtype=bool)
    if n == 0:
        return flags
    b = det.boxes
    if tile.x1 > 0:
        flags[:, 0] = b[:, 0] <= tile.x1 + margin
    if tile.y1 > 0:
        flags[:, 1] = b[:, 1] <= tile.y1 + margin
    if tile.x2 < image_w:
        flags[:, 2] = b[:, 2] >= tile.x2 - margin
    if tile.y2 < image_h:
        flags[:, 3] = b[:, 3] >= tile.y2 - margin
    return flags


def soft_nms(boxes, scores, iou_thresh: float, sigma: float,
             floor: float) -> np.ndarray:
    """Soft-NMS (Bodla et al., ICCV 2017), returning indices by decayed score."""
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64).copy()
    alive = np.ones(len(scores), dtype=bool)
    while alive.any():
        i = int(np.argmax(np.where(alive, scores, -np.inf)))
        alive[i] = False
        rest = np.flatnonzero(alive)
        if len(rest) == 0:
            break
        ious = iou_matrix(boxes[i][None, :], boxes[rest])[0]
        hit = ious > iou_thresh
        if hit.any():
            scores[rest[hit]] *= np.exp(-(ious[hit] ** 2) / sigma)
            dead = scores[rest] < floor
            alive[rest[dead]] = False
    keep = np.flatnonzero(scores >= floor)
    return keep[np.argsort(-scores[keep])]


def nms(boxes, scores, iou_thresh: float) -> list[int]:
    """Standard greedy NMS; uses torchvision when available."""
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if len(boxes) == 0:
        return []
    try:
        from torchvision.ops import nms as _tv_nms
    except Exception:
        _tv_nms = None
    if _tv_nms is not None:
        keep_t = _tv_nms(torch.from_numpy(boxes), torch.from_numpy(scores),
                         float(iou_thresh))
        return keep_t.tolist()
    order = np.argsort(-scores)
    keep: list[int] = []
    suppressed = np.zeros(len(order), dtype=bool)
    for i, oi in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(int(oi))
        rest = order[i + 1:]
        live = ~suppressed[i + 1:]
        if not live.any():
            break
        ious = iou_matrix(boxes[oi][None, :], boxes[rest])[0]
        suppressed[i + 1:] |= (ious > iou_thresh) & live
    return keep


def _cluster(boxes, scores, sim: np.ndarray, thresh: float):
    """Greedy score-ordered clustering on a similarity matrix."""
    order = np.argsort(-np.asarray(scores))
    assigned = np.full(len(boxes), -1, dtype=int)
    clusters: list[list[int]] = []
    for oi in order:
        if assigned[oi] != -1:
            continue
        cid = len(clusters)
        members = [int(oi)]
        assigned[oi] = cid
        cand = np.flatnonzero((assigned == -1) & (sim[oi] > thresh))
        for c in cand:
            assigned[c] = cid
            members.append(int(c))
        clusters.append(members)
    return clusters


def _fuse(boxes, scores, members, cfg: MergeConfig):
    """Score-weighted coordinate fusion over the near-duplicate members only."""
    m = np.asarray(members)
    seed = m[int(np.argmax(scores[m]))]
    if not cfg.fuse_boxes or len(m) == 1:
        return boxes[seed].copy(), float(scores[seed])
    ious = iou_matrix(boxes[seed][None, :], boxes[m])[0]
    near = m[ious >= cfg.fuse_min_iou]
    if len(near) < 2:
        return boxes[seed].copy(), float(scores[seed])
    w = scores[near]
    w = w / w.sum()
    return (boxes[near] * w[:, None]).sum(axis=0), float(scores[m].max())


def _stitch_pairs(boxes, scores, labels, flags, cfg: MergeConfig,
                  class_agnostic: bool, tile_ids=None):
    """Stitch truncated fragments of one object across a shared tile seam."""
    n = len(boxes)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    def _try(axis: int):
        # axis 0 -> vertical seam (x), axis 1 -> horizontal seam (y)
        lo_flag = 2 if axis == 0 else 3     # truncated on its far side
        hi_flag = 0 if axis == 0 else 1     # truncated on its near side
        far_coord = 2 if axis == 0 else 3
        near_coord = 0 if axis == 0 else 1
        ax_lo = 1 if axis == 0 else 0       # the along-seam axis
        ax_hi = 3 if axis == 0 else 2

        # Far-side-truncated fragments (tile A side of the seam).
        left = np.flatnonzero(flags[:, lo_flag])
        if len(left) == 0:
            return
        # Near-side candidates: near-side-flagged boxes plus any box that can
        # pair with a flagged fragment under condition (b).
        near_of_flagged = np.abs(
            boxes[:, None, near_coord]
            - boxes[left, far_coord][None, :]).min(axis=1)
        overlaps_flagged = (
            (boxes[:, None, near_coord]
             <= boxes[left, far_coord][None, :] + cfg.stitch_gap_px)
            & (boxes[:, None, near_coord] > boxes[left, near_coord][None, :])
            & (boxes[:, None, far_coord]
               > boxes[left, far_coord][None, :])
            ).any(axis=1)
        right = np.union1d(
            np.flatnonzero(overlaps_flagged),
            np.flatnonzero(near_of_flagged <= cfg.stitch_gap_px))
        right = np.union1d(right, np.flatnonzero(flags[:, hi_flag]))
        if len(right) == 0:
            return

        for i in left:
            for j in right:
                if i == j:
                    continue
                if not class_agnostic and labels[i] != labels[j]:
                    continue
                if (cfg.stitch_require_diff_tile and tile_ids is not None
                        and tile_ids[i] == tile_ids[j]):
                    continue
                # condition (b): truncated edges meet or spans overlap the seam.
                edges_meet = (abs(boxes[j, near_coord]
                                  - boxes[i, far_coord])
                              <= cfg.stitch_gap_px)
                spans_seam = (boxes[j, near_coord]
                              <= boxes[i, far_coord] + cfg.stitch_gap_px
                              and boxes[i, near_coord] < boxes[j, near_coord]
                              and boxes[j, far_coord] > boxes[i, far_coord])
                if not (edges_meet or spans_seam):
                    continue
                # condition (a): orthogonal alignment.
                lo = max(boxes[i, ax_lo], boxes[j, ax_lo])
                hi = min(boxes[i, ax_hi], boxes[j, ax_hi])
                ov = hi - lo
                span_i = boxes[i, ax_hi] - boxes[i, ax_lo]
                span_j = boxes[j, ax_hi] - boxes[j, ax_lo]
                smaller = min(span_i, span_j)
                if smaller <= 0 or ov <= 0:
                    continue
                if ov / smaller < cfg.stitch_align_ratio:
                    continue
                bigger = max(span_i, span_j)
                if bigger / max(smaller, 1e-6) > cfg.stitch_size_ratio:
                    continue
                union(int(i), int(j))

    _try(0)
    _try(1)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return groups


def _merge_one_class(boxes, scores, labels, flags, cfg: MergeConfig,
                     class_agnostic: bool, tile_ids=None):
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

    if cfg.strategy == "nms":
        keep = nms(boxes, scores, cfg.iou_thresh)
        return boxes[keep], scores[keep], labels[keep]

    if cfg.strategy == "nmm":
        sim = ios_matrix(boxes, boxes)
        np.fill_diagonal(sim, 0.0)
        clusters = _cluster(boxes, scores, sim, cfg.ios_thresh)
        ob, os_, ol = [], [], []
        for members in clusters:
            best = members[int(np.argmax(scores[members]))]
            ob.append(boxes[best])
            os_.append(float(scores[best]))
            ol.append(int(labels[best]))
        return np.asarray(ob), np.asarray(os_), np.asarray(ol, dtype=int)

    if cfg.strategy != "boundary_aware":
        raise ValueError(f"unknown merge strategy {cfg.strategy!r}")

    # --- step 1: stitch truncated fragments across shared tile seams ------
    groups = _stitch_pairs(boxes, scores, labels, flags, cfg, class_agnostic,
                           tile_ids)
    sb, ss, sl, sf = [], [], [], []
    for members in groups.values():
        m = np.asarray(members)
        if len(m) == 1:
            sb.append(boxes[m[0]])
            ss.append(float(scores[m[0]]))
            sl.append(int(labels[m[0]]))
            sf.append(flags[m[0]])
        else:
            # Union: restore the object's full extent.
            u = np.array([boxes[m, 0].min(), boxes[m, 1].min(),
                          boxes[m, 2].max(), boxes[m, 3].max()])
            if cfg.stitch_score == "noisy_or":
                p = np.clip(scores[m], 0, 0.999)
                sc = float(1.0 - np.prod(1.0 - p))
            else:
                sc = float(scores[m].max())
            # Union is truncated on a side only if that extreme member was.
            nf = np.zeros(4, dtype=bool)
            for k, red in enumerate((np.argmin, np.argmin, np.argmax,
                                      np.argmax)):
                nf[k] = bool(flags[m[int(red(boxes[m, k]))], k])
            sb.append(u)
            ss.append(sc)
            sl.append(int(labels[m[int(np.argmax(scores[m]))]]))
            sf.append(nf)
    sb = np.asarray(sb).reshape(-1, 4)
    ss = np.asarray(ss)
    sl = np.asarray(sl, dtype=int)
    sf = np.asarray(sf).reshape(-1, 4)

    # --- step 2: standard greedy NMS at IoU 0.5 (Section 3.5.1) ------------
    if cfg.soft_nms:
        keep = soft_nms(sb, ss, cfg.iou_thresh, cfg.soft_nms_sigma,
                        cfg.soft_nms_floor).tolist()
    else:
        keep = nms(sb, ss, cfg.iou_thresh)
    # Augmented similarity: suppress on IoU, or IOS for edge-flagged pairs.
    if cfg.use_ios_for_edges and sf.any(axis=1).any():
        edged = sf.any(axis=1)
        order = np.argsort(-ss)
        keep = []
        suppressed = np.zeros(len(sb), dtype=bool)
        iou = iou_matrix(sb, sb)
        np.fill_diagonal(iou, 0.0)
        ios = ios_matrix(sb, sb)
        np.fill_diagonal(ios, 0.0)
        pair_edged = edged[:, None] | edged[None, :]
        for i, oi in enumerate(order):
            if suppressed[i]:
                continue
            keep.append(int(oi))
            rest = order[i + 1:]
            live = ~suppressed[i + 1:]
            if not live.any():
                break
            sup = ((iou[oi, rest] > cfg.iou_thresh)
                   | ((ios[oi, rest] > cfg.ios_thresh)
                      & pair_edged[oi, rest]))
            suppressed[i + 1:] |= sup & live
        keep = keep

    ob, os_, ol = [], [], []
    for k in keep:
        # Optional fusion of near-duplicates around each NMS keeper.
        if cfg.fuse_boxes:
            ious = iou_matrix(sb[k][None, :], sb)[0]
            near = np.flatnonzero(ious >= cfg.fuse_min_iou)
        else:
            near = np.array([k])
        if len(near) >= 2:
            box, sc = _fuse(sb, ss, near, cfg)
        else:
            box, sc = sb[k].copy(), float(ss[k])
        ob.append(box)
        os_.append(max(sc, float(ss[k])))
        ol.append(int(sl[k]))
    return (np.asarray(ob).reshape(-1, 4), np.asarray(os_),
            np.asarray(ol, dtype=int))


def merge_detections(det: Detections, cfg: MergeConfig) -> Detections:
    """Merge one image's pooled tile detections into a final prediction set."""
    if len(det) == 0:
        return Detections.empty()

    keep = det.scores >= cfg.score_thresh
    det = det.select(np.flatnonzero(keep))
    if len(det) == 0:
        return Detections.empty()

    flags = det.edge_flags
    if flags is None:
        flags = np.zeros((len(det), 4), dtype=bool)

    tids = det.tile_ids
    if tids is None:
        tids = np.full(len(det), -1, dtype=int)

    if cfg.class_agnostic:
        b, s, l = _merge_one_class(det.boxes, det.scores, det.labels, flags,
                                   cfg, True, tids)
    else:
        bs, ss, ls = [], [], []
        for c in np.unique(det.labels):
            m = det.labels == c
            b, s, l = _merge_one_class(det.boxes[m], det.scores[m],
                                       det.labels[m], flags[m], cfg, False,
                                       tids[m])
            bs.append(b)
            ss.append(s)
            ls.append(l)
        b = np.concatenate(bs, axis=0) if bs else np.zeros((0, 4))
        s = np.concatenate(ss, axis=0) if ss else np.zeros(0)
        l = np.concatenate(ls, axis=0) if ls else np.zeros(0, dtype=int)

    if len(s) > cfg.max_detections:
        idx = np.argsort(-s)[:cfg.max_detections]
        b, s, l = b[idx], s[idx], l[idx]

    return Detections(boxes=b, scores=s, labels=l)
