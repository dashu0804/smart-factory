#!/usr/bin/env bash
# 2.1 实验：只用新录的 20 条随机位示范（不混旧数据、不重复）→ 转换 → 训练
set -uo pipefail
cd "$(dirname "$0")/.."
source reproduce/leisaac_env.sh >/dev/null 2>&1
export PATH="$(dirname "$LR_PY"):$PATH"

rm -rf datasets/lerobot/sf_banana_2_1
"$LR_PY" scripts/convert/hdf5_to_lerobot_v3.py \
  --hdf5 datasets/sf_pick_banana_2_1.hdf5 --repo_id sf_banana_2_1 --root datasets/lerobot \
  --task "把香蕉放进收纳盒" --fps 30 --trim_idle --smooth_actions 9 --verify \
  > logs/convert_2.1.log 2>&1
echo "[chain] 转换结束 rc=$?"

"$LR_PY" -m lerobot.scripts.lerobot_train \
  --dataset.repo_id=sf_banana_2_1 \
  --dataset.root=datasets/lerobot/sf_banana_2_1 \
  --dataset.video_backend=pyav \
  --policy.type=act --policy.device=cuda \
  --output_dir=outputs/train/sf_banana_act_2.1 \
  --job_name=sf_banana_act_2.1 \
  --steps=20000 --batch_size=16 --num_workers=4 \
  --save_freq=2500 --log_freq=50 --seed=42 \
  --wandb.enable=false --policy.push_to_hub=false 2>&1 | tee logs/train_2.1.log
