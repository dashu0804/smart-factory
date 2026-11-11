#!/usr/bin/env bash
# 启动 2.0 训练（香蕉随机位数据，新数据权重 2 倍）
set -euo pipefail
cd "$(dirname "$0")/.."

source reproduce/leisaac_env.sh >/dev/null 2>&1
export PATH="$(dirname "$LR_PY"):$PATH"

exec "$LR_PY" -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=sf_banana_2_0 \
  --dataset.root=datasets/lerobot/sf_banana_2_0 \
  --dataset.video_backend=pyav \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=outputs/train/sf_banana_act_2.0 \
  --job_name=sf_banana_act_2.0 \
  --steps=20000 \
  --batch_size=16 \
  --num_workers=4 \
  --save_freq=2500 \
  --log_freq=50 \
  --seed=42 \
  --wandb.enable=false \
  --policy.push_to_hub=false
