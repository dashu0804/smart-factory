#!/usr/bin/env bash
# 3.5：用同一批 3.3b 数据（40 条抖动采集 jit_40），保留图像增强
# 目的：用带位姿抖动的示范（香蕉 ±2 cm / yaw ±4°）治好"停车差一点就全崩"
set +u
cd "$(dirname "$0")/.." || exit 1
source reproduce/leisaac_env.sh
export PATH="$(dirname $LR_PY):$PATH"
exec lerobot-train \
  --dataset.repo_id=sf_banana_3_6 \
  --dataset.root=datasets/lerobot/sf_banana_3_6 \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.max_num_transforms=3 \
  --policy.type=act --policy.device=cuda \
  --output_dir=outputs/train/sf_banana_act_3.6 \
  --job_name=sf_banana_act_3.6 \
  --steps=20000 --batch_size=16 --num_workers=4 \
  --save_freq=2500 --log_freq=50 --seed=42 \
  --wandb.enable=false --policy.push_to_hub=false
