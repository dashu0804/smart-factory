#!/usr/bin/env bash
# 2.1 续训（暖启动）：从 005000 的权重继续再训 15000 步（等价总量 20000 步）
# 注：lerobot 0.4.2 的 --resume 需要 train_config.json，而它没被保存，故用 pretrained_path 暖启动。
set -euo pipefail
cd "$(dirname "$0")/.."
source reproduce/leisaac_env.sh >/dev/null 2>&1
export PATH="$(dirname "$LR_PY"):$PATH"

exec "$LR_PY" -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=sf_banana_2_1 \
  --dataset.root=datasets/lerobot/sf_banana_2_1 \
  --dataset.video_backend=pyav \
  --policy.type=act --policy.device=cuda \
  --policy.pretrained_path=outputs/train/sf_banana_act_2.1/checkpoints/005000/pretrained_model \
  --output_dir=outputs/train/sf_banana_act_2.1b \
  --job_name=sf_banana_act_2.1b \
  --steps=15000 --batch_size=16 --num_workers=4 \
  --save_freq=2500 --log_freq=50 --seed=42 \
  --wandb.enable=false --policy.push_to_hub=false
