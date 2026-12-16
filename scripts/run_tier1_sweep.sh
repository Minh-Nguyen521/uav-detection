#!/bin/zsh
# Tier-1.1 sweep: score threshold on a 200-image subset, DATnet-balanced only.
cd /Users/minh/Code/Project/NienLuan/ChuyenNganh
for th in 0.05 0.10 0.15 0.20; do
  echo "=== thresh $th start $(date) ==="
  env PYTHONPATH=training:training/scripts ~/.venvs/uav/bin/python inference/evaluate_tiling.py \
    --checkpoint training/models/yolov8/best.pt \
    --split-dir VisDrone2019-DET-test-dev \
    --density-net training/models/shufflenet_density_in512_seed42/density_shufflenet_density_in512_seed42_best.pth \
    --tiles 512 --tag t11_th${th} --device mps --batch-size 8 \
    --score-thresh $th --limit 200 \
    --only DATnet-balanced uniform-512
  echo "=== thresh $th exit $? $(date) ==="
done

# Tier-1.2: noisy-or stitched score at the winning threshold is evaluated separately.
