#!/usr/bin/env bash
# 比赛流程演示（两段式，兜底路径）：
#   ① 开车：ROS 侧读 /odom 闭环对齐到作业位（align_to_pose.py，实测 3.7~4.0 mm）
#   ② 抓取：评测脚本接力（策略 3.7 + 自动收臂，实测 40/40）
# 首选路径是单会话版 tools/run_nav_grasp.sh（5 段折线航点，不重启仿真、全程录帧）。
# 用法：bash tools/run_competition.sh [回合数]
set +u   # ROS 的 setup.bash 里有未定义变量，set -u 会让 source 直接退出
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
EP="${1:-1}"
CKPT="${CKPT:-outputs/train/sf_banana_act_3.7/checkpoints/030000/pretrained_model}"
OUT="$ROOT/eval_competition"
REC="$OUT/rec"
LOG="$ROOT/logs/competition_$(date +%H%M%S).log"

echo "== ① 清理旧进程 ==" | tee -a "$LOG"
pkill -x lifecycle_manager 2>/dev/null; pkill -x map_server 2>/dev/null
pkill -f "act_action[_]server" 2>/dev/null
pkill -f "chassis[_]teleop" 2>/dev/null
sleep 2

echo "== ② 起仿真（世界坐标系里程计，默认起点）==" | tee -a "$LOG"
nohup bash reproduce/ros2_chassis_teleop.sh --headless --odom_frame world \
      --max_seconds 1800 >> "$LOG" 2>&1 &
SIM_PID=$!
for i in $(seq 1 90); do
  ss -ltn 2>/dev/null | grep -q ':5560' && break
  sleep 2
done
echo "   仿真桥接端口 5560 就绪（pid=$SIM_PID）" | tee -a "$LOG"

echo "== ③ 起 ROS 桥接客户端 ==" | tee -a "$LOG"
source /opt/ros/humble/setup.bash
nohup python3 scripts/ros2_leisaac_bridge.py --sim_host 127.0.0.1 --sim_port 5560 \
      >> "$LOG" 2>&1 &
BR_PID=$!
sleep 8

echo "== ④ 开车到作业位 (2.70, 0.95, 180°) ==" | tee -a "$LOG"
ALIGN_JSON="$ROOT/logs/align_last.json"
rm -f "$ALIGN_JSON"
for attempt in 1 2; do
  echo "   开车尝试 $attempt/2" | tee -a "$LOG"
  python3 tools/align_to_pose.py --x 2.70 --y 0.95 --yaw 3.1416         --out_json "$ALIGN_JSON" 2>&1 | tee -a "$LOG"
  DRIVE_RC=${PIPESTATUS[0]}
  [ "$DRIVE_RC" -eq 0 ] && break
  echo "   ✗ 未收敛，重试" | tee -a "$LOG"
done

# ★ 对齐失败必须终止：两次重试都 FAIL 时不得进入抓取。
#   依据 11_现场运行/05：香蕉 3.7 在 11.3 mm 偏差下首包动作塌缩、整回合抓空，
#   带着坏位姿去抓只会浪费时间并污染结果，故直接中止本次运行。
ALIGN_OK=$(python3 -c "import json,sys;d=json.load(open('$ALIGN_JSON'));print(1 if d.get('ok') else 0)" 2>/dev/null || echo 0)
if [ "$ALIGN_OK" != "1" ]; then
  echo "== ✗ 停车对齐未达标，中止（不进入抓取） ==" | tee -a "$LOG"
  echo "   实测：$(cat "$ALIGN_JSON" 2>/dev/null | head -c 200)" | tee -a "$LOG"
  echo "   应急放宽：ALIGN_PASS_MM=12 ALIGN_PASS_DEG=0.35 bash tools/run_competition.sh" | tee -a "$LOG"
  kill "$SIM_PID" "$BR_PID" 2>/dev/null
  exit 2
fi

# 抓取阶段不再回到"理想位"，而是用**车真正停下的位置**（保留导航误差）
START_X=2.70; START_Y=0.95; START_YAW=3.1416
if [ -f "$ALIGN_JSON" ]; then
  read -r START_X START_Y START_YAW < <(~/miniconda3/envs/leisaac-lerobot-sim/bin/python -c \
    "import json;d=json.load(open('$ALIGN_JSON'));print(d['x'],d['y'],d['yaw'])")
  echo "   抓取起点 = 实测落点 ($START_X, $START_Y, $START_YAW)（残余 $(echo $ALIGN_JSON) ）" | tee -a "$LOG"
fi

echo "== ⑤ 收尾：停仿真与桥接 ==" | tee -a "$LOG"
kill -TERM "$BR_PID" 2>/dev/null
kill -TERM "$SIM_PID" 2>/dev/null
sleep 3
pkill -f "chassis[_]teleop" 2>/dev/null
sleep 2

echo "== ⑥ 抓取 + 收臂 + 开车去停放区（同一次仿真会话内完成，最多试 3 次）==" | tee -a "$LOG"
mkdir -p "$OUT"
RC=1
GOOD_EP=""
for TRY in 1 2 3; do
  echo "  — 第 $TRY/3 次 —" | tee -a "$LOG"
  REC_TRY="${REC}_try${TRY}"
  rm -rf "$REC_TRY"
  EXTRA_ARGS="--drive_park --park_goal 3.55,2.55,1.5708" \
  START_X="$START_X" START_Y="$START_Y" START_YAW="$START_YAW" \
    bash tools/eval_park_one.sh "$CKPT" "$REC_TRY" 2>&1 | tee -a "$LOG"
  if grep -q "✅ 在盒内" "$LOG"; then
    RC=0; GOOD_EP="$REC_TRY/ep1"; echo "  ✔ 抓取成功（第 $TRY 次）" | tee -a "$LOG"
    if grep -q "\[drive\].*PASS" "$LOG"; then PARK_RC=0; echo "  ✔ 已进停放区" | tee -a "$LOG"; fi
    break
  fi
done

echo "== ⑦ 拼视频 ==" | tee -a "$LOG"
if [ -n "$GOOD_EP" ] && [ -d "$GOOD_EP" ]; then
  ~/miniconda3/envs/leisaac-lerobot-sim/bin/python tools/make_video.py \
      --dir "$GOOD_EP" --out "$ROOT/videos/competition_run" --fps 12 2>&1 | tee -a "$LOG"
else
  echo "  （3 次都失败，没有出片）" | tee -a "$LOG"
fi

echo "== 完成（开车 rc=$DRIVE_RC，抓取 rc=$RC，停车 rc=$PARK_RC）日志：$LOG =="
exit $RC
