#!/usr/bin/env bash
# 2.1b 断电后续训：直接用 checkpoint 里的 train_config.json 真续训（2.1b 这版有保存它）
set -euo pipefail
cd "$(dirname "$0")/.."
source reproduce/leisaac_env.sh >/dev/null 2>&1
export PATH="$(dirname "$LR_PY"):$PATH"
CKPT_DIR=outputs/train/sf_banana_act_2.1b
exec "$LR_PY" -m lerobot.scripts.lerobot_train \
  --config_path="$CKPT_DIR/checkpoints/005000/pretrained_model/train_config.json" \
  --resume=true \
  --steps=15000 \
  --output_dir="$CKPT_DIR"
