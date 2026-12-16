from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["CostModel", "CostReport"]


@dataclass
class CostReport:
    passes: int = 0
    coarse_passes: int = 0
    fine_passes: int = 0
    input_pixels: int = 0
    coarse_input_pixels: int = 0
    gflops: float = 0.0
    wall_ms: float = 0.0
    n_images: int = 0

    def per_image(self) -> dict:
        n = max(1, self.n_images)
        return {
            "passes_per_image": self.passes / n,
            "fine_passes_per_image": self.fine_passes / n,
            "coarse_passes_per_image": self.coarse_passes / n,
            "megapixels_in_per_image": self.input_pixels / n / 1e6,
            "gflops_per_image": self.gflops / n,
            "wall_ms_per_image": self.wall_ms / n,
            "coarse_share_of_cost": (
                self.coarse_input_pixels / self.input_pixels
                if self.input_pixels else 0.0
            ),
        }

    def merged(self, other: "CostReport") -> "CostReport":
        return CostReport(
            passes=self.passes + other.passes,
            coarse_passes=self.coarse_passes + other.coarse_passes,
            fine_passes=self.fine_passes + other.fine_passes,
            input_pixels=self.input_pixels + other.input_pixels,
            coarse_input_pixels=(self.coarse_input_pixels
                                 + other.coarse_input_pixels),
            gflops=self.gflops + other.gflops,
            wall_ms=self.wall_ms + other.wall_ms,
            n_images=self.n_images + other.n_images,
        )


@dataclass
class CostModel:
    """Backbone constant ``gflops_per_megapixel``; set from a real profile
    before quoting absolute GFLOP numbers (ratios between policies hold
    regardless)."""

    gflops_per_megapixel: float = 8.9
    records: list = field(default_factory=list)

    def report(self, pass_inputs: list[int], coarse_flags: list[bool],
               wall_ms: float, n_images: int = 1) -> CostReport:
        pi = np.asarray(pass_inputs, dtype=np.int64)
        cf = np.asarray(coarse_flags, dtype=bool)
        px = pi ** 2
        total_px = int(px.sum())
        coarse_px = int(px[cf].sum()) if len(px) else 0
        return CostReport(
            passes=len(pi),
            coarse_passes=int(cf.sum()),
            fine_passes=int((~cf).sum()),
            input_pixels=total_px,
            coarse_input_pixels=coarse_px,
            gflops=total_px / 1e6 * self.gflops_per_megapixel,
            wall_ms=wall_ms,
            n_images=n_images,
        )
