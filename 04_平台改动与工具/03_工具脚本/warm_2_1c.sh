#!/usr/bin/env bash
# 2.1c（第二套方案）：从 2.1b 最终 checkpoint 再补训 20000 步，冲 4 万步总量。
# 触发条件：2.1b 评测未达标但离线幅度仍在上升（继续训练有希望）。
set -euo pipefail
cd "$(dirname "$0")/.."
source reproduce/leisaac_env.sh >/dev/null 2>&1
export PATH="$(dirname "$LR_PY"):$PATH"
CKPT="${1:-outputs/train/sf_banana_act_2.1b/checkpoints/015000/pretrained_model}"
exec "$LR_PY" -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=sf_banana_2_1 \
  --dataset.root=datasets/lerobot/sf_banana_2_1 \
  --dataset.video_backend=pyav \
  --policy.type=act --policy.device=cuda \
  --policy.pretrained_path="$CKPT" \
  --output_dir=outputs/train/sf_banana_act_2.1c \
  --job_name=sf_banana_act_2.1c \
  --steps=20000 --batch_size=16 --num_workers=4 \
  --save_freq=2500 --log_freq=50 --seed=7 \
  --wandb.enable=false --policy.push_to_hub=false
