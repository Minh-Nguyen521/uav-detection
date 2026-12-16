#!/bin/bash
# Reproduces checkpoint density_tiny_wide_in512_seed42.sh exactly read from its run report).
# Run from training/:  bash rerun/density_tiny_wide_in512_seed42.sh
set -e
cd "$(dirname "$0")/.."
uv run python scripts/train_density.py \
    --arch tiny_wide --objective binary --seed 42 --data-dir data \
    --epochs 20 --batch-size 8 --input-size 512 --lr 1e-3 \
    --tile 256 --overlap 0.2 --device mps --workers 2 \
    --detector-gflops 28.6
