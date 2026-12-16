#!/bin/bash
# Reproduces checkpoint density_tiny_binary_in512_seed42_dw exactly (dense-weighted variant, train_density_dw.py).
# Run from training/:  bash rerun/density_tiny_binary_in512_seed42_dw.sh
set -e
cd "$(dirname "$0")/.."
uv run python scripts/train_density_dw.py \
    --arch tiny --objective binary --seed 42 --data-dir data \
    --epochs 20 --batch-size 8 --input-size 512 \
    --tile 256 --overlap 0.2 --device mps --workers 2 --dw-alpha 2.0 \
    --detector-gflops 28.6
