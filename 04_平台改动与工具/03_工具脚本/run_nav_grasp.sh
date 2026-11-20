#!/usr/bin/env bash
# 一次仿真会话跑完整流程并全程录帧（**用 banana37 版评测脚本**：本脚本依赖 --drive_first/--spawn/--drive_waypoints，
# 这三个参数只在 eval_act_smartfactory_banana37.py 里；通用实验版已删除折线行驶能力）：
#
#   出生点 (0.45,2.55,0) → 自己开到作业位 (2.70,0.95,π) → 抓香蕉入盒 → 收臂 → 开到停放区 (3.55,2.55,π/2)
# 用法：bash tools/run_nav_grasp.sh [输出目录名]
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CKPT="${CKPT:-$ROOT/outputs/train/sf_banana_act_3.7/checkpoints/030000/pretrained_model}"
OUTNAME="${1:-eval_full_nav}"
REC="$ROOT/$OUTNAME/rec"
LOG="$ROOT/logs/${OUTNAME}.log"
PY="${PY:-$HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python}"
mkdir -p "$ROOT/logs" "$ROOT/$OUTNAME"
rm -rf "$REC"
: > "$LOG"

echo "== ① 清旧进程 ==" | tee -a "$LOG"
pkill -f "act_action[_]server" 2>/dev/null
pkill -f "chassis[_]teleop" 2>/dev/null
sleep 2

echo "== ② 起策略服务端（3.7 / 030000）==" | tee -a "$LOG"
"$PY" scripts/evaluation/act_action_server.py --checkpoint_path "$CKPT" --port 5556 \
      > /tmp/act_server_nav.log 2>&1 &
SVPID=$!
for _ in $(seq 1 60); do
  ss -ltn 2>/dev/null | grep -q ':5556' && break
  sleep 2
done

echo "== ③ 完整流程（开车→抓取→收臂→停车），全程录帧 ==" | tee -a "$LOG"
${ISAAC_PY:-$HOME/isaac-sim-6.0.1/python.sh} scripts/evaluation/eval_act_smartfactory_banana37.py \
  --headless --episodes 1 --max_steps 700 --horizon 10 \
  --park --drive_park --park_goal 3.55,2.55,1.5708 \
  --drive_first --spawn "0.45,2.55,0.0" --drive_waypoints "2.800,2.550,0.000;2.800,2.550,-1.5708;2.800,0.950,-1.5708;2.800,0.950,-3.1416;2.700,0.950,-3.1416" \
  --start_x 2.70 --start_y 0.95 --start_yaw 3.1416 \
  --save_frames --record_dir "$REC" --out "$ROOT/$OUTNAME" 2>&1 \
  | grep -E "^\[eval\]|^\[park\]|^\[drive\]|^\[task\]" | tee -a "$LOG"
RC=${PIPESTATUS[0]}

kill -TERM "$SVPID" 2>/dev/null
sleep 2

echo "== ④ 拼视频 ==" | tee -a "$LOG"
if [ -d "$REC/ep1" ]; then
  N=$(ls "$REC/ep1" | wc -l)
  echo "   帧数：$N" | tee -a "$LOG"
  "$PY" tools/make_video.py --dir "$REC/ep1" --out "$ROOT/videos/nav_grasp_full" --fps 15 2>&1 | tee -a "$LOG"
else
  echo "   （没有录到帧）" | tee -a "$LOG"
fi
echo "== 完成 rc=$RC 日志：$LOG ==" | tee -a "$LOG"
