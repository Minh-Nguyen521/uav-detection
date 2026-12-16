#!/usr/bin/env python3
"""Density-weighted occupancy training (patches train_density's loss with 1+alpha*density weighting)."""

from __future__ import annotations

import argparse
import math
import sys

import torch
import torch.nn.functional as F

import train_density as TD


def weighted_density_loss_factory(alpha: float):
    """Build a ``density_loss`` replacement with dense-cell upweighting."""

    def density_loss_dw(pred: torch.Tensor, dens: torch.Tensor,
                        scale: torch.Tensor, objective: str,
                        loss_scale: float, count_weight: float):
        """Weighted BCE on occupancy (signature matches train_density)."""
        occ = (dens > 1e-6).float()
        # Cap local count so one crowded cell cannot dominate the batch.
        local = dens.clamp(min=0.0, max=10.0)
        weight = 1.0 + alpha * local
        loss = F.binary_cross_entropy_with_logits(
            pred[:, 0], occ, weight=weight, reduction="mean")
        # Report the effective emphasis (mean positive weight).
        parts = {
            "pos_weight_mean": float((weight * occ).sum()
                                     / occ.sum().clamp(min=1.0)),
        }
        return loss, parts

    return density_loss_dw


def main() -> int:
    # Pull --dw-alpha out of argv before handing the rest to train_density.
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--dw-alpha", type=float, default=2.0,
                    help="dense-cell emphasis: positive-cell weight is "
                         "1 + alpha * local object count (0 = baseline)")
    dw_args, rest = ap.parse_known_args()

    TD.density_loss = weighted_density_loss_factory(dw_args.dw_alpha)
    sys.argv = [sys.argv[0]] + rest

    # Route artefacts into the model folder's `dw/` subtree so this variant
    # cannot overwrite the baseline's files (run names are deliberately the
    # same; the arms differ only in the loss).
    import _bootstrap as B

    _orig_model_dir = B.model_dir

    def dw_model_dir(stem: str):
        return _orig_model_dir(stem) / "dw"

    B.model_dir = dw_model_dir
    TD.B.model_dir = dw_model_dir  # train_density resolves it at call time

    print(f"[dw] dense-weighted occupancy: alpha={dw_args.dw_alpha} "
          f"(0 would reduce to the baseline)")
    print(f"[dw] artefacts routed to {dw_model_dir('density_tiny_binary_in512_seed42')}")
    return TD.main()


if __name__ == "__main__":
    raise SystemExit(main())
