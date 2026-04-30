#!/bin/bash
# ph2d pi05 post-training script (MSE=10, CE=1)
# 7x H20 GPUs, DeepSpeed ZeRO-2, bf16
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash configs/ph2d/train_ph2d_pi05.sh
# num_processes: 2 gpu数量，还要改一个batch_size  num_processes*batch_size

cd /data/OpenTau

opentau-train \
  --accelerate-config configs/ph2d/ph2d_pi05_accelerate_config.yaml \
  --policy.path=/data/TensorAuto_pi05_base \
  --config_path configs/ph2d/train_ph2d_pi05.yaml
