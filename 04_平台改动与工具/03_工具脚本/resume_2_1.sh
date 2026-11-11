#!/usr/bin/env bash
# 明天恢复 2.1 训练（从 checkpoints/last 续训）
#
# 当前状态（2026-11-08 23:04 手动停止）：
#   已训到 step 7000，最后完整 checkpoint = 005000
#   数据集 datasets/lerobot/sf_banana_2_1 已转换完成（20 集 / 9103 帧），无需重转
#
# 用法：cd ~/leisaac && bash tools/resume_2_1.sh
# 想直接从头训就用 tools/chain_2_1.sh（会重新转换）
set -euo pipefail
cd "$(dirname "$0")/.."

source reproduce/leisaac_env.sh >/dev/null 2>&1
export PATH="$(dirname "$LR_PY"):$PATH"

exec "$LR_PY" -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=sf_banana_2_1 \
  --dataset.root=datasets/lerobot/sf_banana_2_1 \
  --dataset.video_backend=pyav \
  --policy.type=act --policy.device=cuda \
  --output_dir=outputs/train/sf_banana_act_2.1 \
  --job_name=sf_banana_act_2.1 \
  --resume=true \
  --steps=20000 --batch_size=16 --num_workers=4 \
  --save_freq=2500 --log_freq=50 --seed=42 \
  --wandb.enable=false --policy.push_to_hub=false
