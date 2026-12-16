#!/bin/zsh
# After the Y9e VisDrone run finishes, evaluate the same executor on UAVDT.
cd /Users/minh/Code/Project/NienLuan/ChuyenNganh
while pgrep -f "evaluate_tiling.py" > /dev/null; do sleep 60; done
echo "=== previous job done, starting UAVDT Y9e $(date) ==="
exec env PYTHONPATH=training:training/scripts ~/.venvs/uav/bin/python inference/evaluate_tiling.py \
  --checkpoint training/models/public/dronefreak_visdrone_yolov9e.pt \
  --split-dir UAVDT \
  --density-net training/models/shufflenet_density_in512_seed42/density_shufflenet_density_in512_seed42_best.pth \
  --tiles 512 256 \
  --tag uavdt_y9e \
  --device mps --batch-size 4
