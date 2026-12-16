#!/bin/zsh
# Recover the one lost cell: uniform-256 recall under YOLOv9e.
cd /Users/minh/Code/Project/NienLuan/ChuyenNganh
while pgrep -f "evaluate_tiling.py" > /dev/null; do sleep 60; done
exec env PYTHONPATH=training:training/scripts ~/.venvs/uav/bin/python inference/evaluate_tiling.py \
  --checkpoint training/models/public/dronefreak_visdrone_yolov9e.pt \
  --split-dir VisDrone2019-DET-test-dev \
  --tiles 512 256 \
  --tag y9e_uniform256 \
  --device mps --batch-size 2 \
  --only uniform-256
