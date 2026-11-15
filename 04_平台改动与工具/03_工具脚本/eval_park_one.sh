#!/usr/bin/env bash
# 单回合：起策略服务端 → 评测 1 回合（抓取 + 自动收臂 + 录像）→ 关服务端
# 用法：bash tools/eval_park_one.sh <checkpoint_pretrained_model_dir> <record_root>
set -u
cd "$(dirname "$0")/.." || exit 1
CKPT="${1:?需要 checkpoint 路径}"
REC="${2:-/home/y7000/leisaac/eval_competition/rec}"
PY=~/miniconda3/envs/leisaac-lerobot-sim/bin/python
OUT="$(dirname "$REC")"

pkill -f "act_action[_]server" 2>/dev/null
sleep 2
"$PY" scripts/evaluation/act_action_server.py --checkpoint_path "$CKPT" --port 5556 \
      > /tmp/act_server.log 2>&1 &
SVPID=$!
for i in $(seq 1 60); do
  ss -ltn 2>/dev/null | grep -q ':5556' && break
  sleep 2
done

mkdir -p "$REC"
~/isaac-sim-6.0.1/python.sh scripts/evaluation/eval_act_smartfactory.py \
    --headless --episodes 1 --max_steps 700 --horizon 10 --park ${EXTRA_ARGS:-} \
    --start_x "${START_X:-2.70}" --start_y "${START_Y:-0.95}" --start_yaw "${START_YAW:-3.1416}" \
    --save_frames --record_dir "$REC" --out "$OUT" 2>&1 | grep -E "^\[eval\]|^\[park\]|^\[drive\]|^\[task\]"
RC=${PIPESTATUS[0]}

kill -TERM "$SVPID" 2>/dev/null
sleep 1
exit $RC
