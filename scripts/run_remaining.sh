#!/bin/zsh
# Remaining UAVDT Y9e policies + uniform-256 recovery, chained.
cd /Users/minh/Code/Project/NienLuan/ChuyenNganh
run() {
  echo "=== $1 start $(date) ==="
  shift
  env PYTHONPATH=training:training/scripts ~/.venvs/uav/bin/python inference/evaluate_tiling.py "$@"
  echo "=== exit $? $(date) ==="
}
run uavdt-rest \
  --checkpoint training/models/public/dronefreak_visdrone_yolov9e.pt \
  --split-dir UAVDT \
  --density-net training/models/shufflenet_density_in512_seed42/density_shufflenet_density_in512_seed42_best.pth \
  --tiles 512 256 --tag uavdt_y9e_rest --device mps --batch-size 4 \
  --only DATnet-balanced DATnet-safe random oracle
run y9e-u256 \
  --checkpoint training/models/public/dronefreak_visdrone_yolov9e.pt \
  --split-dir VisDrone2019-DET-test-dev \
  --tiles 512 256 --tag y9e_uniform256 --device mps --batch-size 2 \
  --only uniform-256
