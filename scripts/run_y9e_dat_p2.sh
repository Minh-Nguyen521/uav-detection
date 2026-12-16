#!/bin/zsh
# Resume YOLOv9e DAT end-to-end: skip policies already measured in the
# completed CSV, run the rest, then merge into tiling_y9e_dat_full.csv.
cd /Users/minh/Code/Project/NienLuan/ChuyenNganh
exec env PYTHONPATH=training:training/scripts ~/.venvs/uav/bin/python inference/evaluate_tiling.py \
  --checkpoint training/models/public/dronefreak_visdrone_yolov9e.pt \
  --split-dir VisDrone2019-DET-test-dev \
  --density-net training/models/shufflenet_density_in512_seed42/density_shufflenet_density_in512_seed42_best.pth \
  --tiles 512 256 \
  --tag y9e_dat_part2 \
  --device mps --batch-size 4 \
  --only DAT-safe DATnet random oracle
