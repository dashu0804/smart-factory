#!/usr/bin/env bash
# 泊车精度实验：在"导航实际落点"附近跑香蕉抓取，量化导航误差对成功率的影响
# 用法: bash tools/eval_dock_test.sh <X> <Y> <YAW> <EPISODES> <TAG>
set -uo pipefail
cd /home/y7000/leisaac
CKPT=outputs/train/sf_banana_act_3.3b/checkpoints/015000
TAG="${5:-dock}"
LOG="logs/eval_dock_${TAG}.log"
OUT="/home/y7000/leisaac/eval_dock_${TAG}"
PORT=5556

for P in $(ss -ltnp 2>/dev/null | grep ":$PORT " | grep -o 'pid=[0-9]*' | cut -d= -f2); do kill -9 "$P" 2>/dev/null; done
sleep 2
"$HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python" scripts/evaluation/act_action_server.py \
  --checkpoint_path "$CKPT/pretrained_model" --port $PORT > "logs/act_server_${TAG}.log" 2>&1 &
SVPID=$!
for i in $(seq 1 90); do ss -ltn 2>/dev/null | grep -q ":$PORT " && break; sleep 1; done

echo "=== 泊车实验 tag=$TAG 位姿=($1, $2, $3) ===" >> "$LOG"
"$HOME/isaac-sim-6.0.1/python.sh" scripts/evaluation/eval_act_smartfactory.py \
  --headless --episodes "$4" --max_steps 700 --horizon 10 --park \
  --start_x "$1" --start_y "$2" --start_yaw "$3" \
  --save_frames --out "$OUT" >> "$LOG" 2>&1
echo "[eval] 结束 成功=$(grep -c '✅' "$LOG") 失败=$(grep -c '❌' "$LOG")" >> "$LOG"
kill -TERM $SVPID 2>/dev/null; sleep 2; kill -9 $SVPID 2>/dev/null
