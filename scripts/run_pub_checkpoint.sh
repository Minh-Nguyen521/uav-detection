#!/bin/zsh
# Run one public checkpoint over full test-dev (whole-frame + uniform-512).
# Usage: run_pub_checkpoint.sh <ckpt-stem> <tag>
cd /Users/minh/Code/Project/NienLuan/ChuyenNganh
exec env PYTHONPATH=training:training/scripts ~/.venvs/uav/bin/python inference/evaluate_tiling.py \
  --checkpoint training/models/public/${1}.pt \
  --split-dir VisDrone2019-DET-test-dev \
  --tiles 512 \
  --tag ${2:-full_${1}} \
  --device mps --batch-size 8 \
  --only full_frame uniform
