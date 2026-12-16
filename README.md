# DAT — Density-Adaptive Tiling for Small Object Detection in UAV Imagery

Thesis code: CT501H — Nguyễn Nhựt Minh (B2306674).

**Small Object Detection in UAV Imagery: A Controlled Evaluation and Density-Adaptive Tiling (DAT)**

Tiled inference (SAHI) lifts small-object detection but wastes ~37–50% of detector
passes on empty tiles. DAT replaces the uniform grid with a tiny density network
(ShuffleNet, 0.25 GFLOPs, 0.05M params) trained by Gaussian splatting that predicts
where objects are, and runs the detector only on selected tiles — keeping AP within
±1.0 point of uniform 512-px tiling while saving 16–41% GFLOPs per frame.

## Results (VisDrone test-dev, full split, measured)

| System | AP | Recall@IoU50 | GFLOPs/frame | Saving |
|---|---|---|---|---|
| Uniform 512-px tiling | 18.3 | 57.8 | 38.0 | — |
| Random-K (K=6) | 5.7 | 19.2 | 21.9 | 42.4% |
| Oracle-K (K=6) | 14.5 | 48.0 | 21.9 | 42.4% |
| **DAT (lean)** | 17.4 | 54.5 | 22.3 | **41.3%** |
| **DAT (balanced)** | 18.3 | 56.7 | 26.2 | **31.0%** |
| **DAT (safe)** | 18.4 | 57.4 | 31.8 | **16.3%** |

## Repository layout

```
main.tex, chapter2.tex, chapter3.tex   — thesis (LaTeX, IEEE style)
references.bib, Makefile               — build with `make`
training/uavdet/                       — core library (tiling, merge, cost model, pipeline)
training/scripts/                       — training, threshold solving, data prep
training/notebooks/                     — visualization demos
inference/                              — end-to-end evaluation, benchmarking, figures
docs/                                   — Vietnamese methodology notes
images/, figures/                       — thesis figures
papers/                                 — related papers referenced
```

## Pipeline

1. **Density network** (512×512 input → 32×32 grid, 2 channels: density + scale)
2. **Tile selection** (threshold + dilation + optional explore)
3. **Detector inference** on selected tiles (YOLO, 640-px input)
4. **Boundary-aware merging** (SAHI-style)

Measured results live in `training/results/*.csv` — every number in the thesis
traces back to these files.

## Setup

```bash
cd training
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# data: VisDrone2019-DET (train/val/test-dev) under training/data/
python scripts/prepare_data.py
```

Weights, datasets, and build artifacts are intentionally not committed.
