#!/usr/bin/env bash
# 茄子 v6 + 香蕉 3.7 全流程串联（跳过搬箱）
#   出生点 → 茄子作业位 → 夹茄子入盒 → 香蕉作业位 → 夹香蕉入盒 → 停放区
#
# 用法：bash tools/run_full_flow.sh [输出目录名]
#   冒烟：ONLY=egg bash tools/run_full_flow.sh smoke_egg
#   换序：ORDER=banana_first bash tools/run_full_flow.sh <名字>
set -uo pipefail

ROOT="$HOME/leisaac"
cd "$ROOT" || exit 1

NAME="${1:-full_v6_$(date +%m%d_%H%M)}"
OUT="$ROOT/runs/$NAME"
REC="$OUT/rec/ep1"
LOG="$ROOT/logs/$NAME.log"
mkdir -p "$OUT" "$REC" "$ROOT/logs"

# 摩擦：按指定 2.0（茄子 v6 采集值与香蕉容忍范围内）
export LEISAAC_GRASP_FRICTION="${LEISAAC_GRASP_FRICTION:-2.0}"
export LEISAAC_RANDOMIZE_BANANA="${LEISAAC_RANDOMIZE_BANANA:-0}"

PY="$HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python"
ISAAC_PY="$HOME/isaac-sim-6.0.1/python.sh"

BANANA_CKPT="$ROOT/outputs/train/sf_banana_act_3.7/checkpoints/030000/pretrained_model"
EGG_CKPT="$ROOT/outputs/train/act_eggplant_6_0/checkpoints/040000/pretrained_model"
BANANA_HORIZON="${BANANA_HORIZON:-10}"
EGG_HORIZON="${EGG_HORIZON:-10}"
ORDER="${ORDER:-egg_first}"
ONLY="${ONLY:-all}"

echo "[flow] 输出 $OUT"
echo "[flow] 摩擦=$LEISAAC_GRASP_FRICTION  顺序=$ORDER  only=$ONLY"
echo "[flow] 香蕉 horizon=$BANANA_HORIZON  茄子 horizon=$EGG_HORIZON"

for f in "$BANANA_CKPT/model.safetensors" "$EGG_CKPT/model.safetensors"; do
  [[ -f "$f" ]] || { echo "[flow] 缺少模型：$f" >&2; exit 1; }
  echo "[flow] 模型 $f  $(sha256sum "$f" | cut -c1-16)…"
done

# ── 清场 ──
for pat in 'act_action[_]server' 'full_flow[.]py' 'eval_act_smartfactory[.]py'; do
  for p in $(pgrep -f "$pat"); do kill "$p" 2>/dev/null; done
done
sleep 2
for i in $(seq 1 30); do
  ss -ltn 2>/dev/null | grep -qE ':(5556|5557) ' || break
  sleep 1
done

# ── 两个策略服务端 ──
"$PY" -u scripts/evaluation/act_action_server.py \
  --checkpoint_path "$BANANA_CKPT" --host 127.0.0.1 --port 5556 --device cuda \
  > "$ROOT/logs/${NAME}_banana_srv.log" 2>&1 &
SRV_B=$!
"$PY" -u scripts/evaluation/act_action_server.py \
  --checkpoint_path "$EGG_CKPT" --host 127.0.0.1 --port 5557 --device cuda \
  > "$ROOT/logs/${NAME}_egg_srv.log" 2>&1 &
SRV_E=$!
trap 'kill $SRV_B $SRV_E 2>/dev/null; wait 2>/dev/null' EXIT

for p in 5556 5557; do
  for i in $(seq 1 60); do
    if (echo > /dev/tcp/127.0.0.1/$p) 2>/dev/null; then echo "[flow] 端口 $p 就绪（${i}s）"; break; fi
    sleep 1
    [[ $i -eq 60 ]] && { echo "[flow] 端口 $p 起不来，看 logs/${NAME}_*_srv.log" >&2; exit 1; }
  done
done

# ── 主流程 ──
echo "[flow] 启动仿真 + 全流程 ... $(date +%H:%M)"
"$ISAAC_PY" tools/full_flow.py --headless \
  --out "$OUT" --record_dir "$REC" --save_frames \
  --banana_port 5556 --banana_horizon "$BANANA_HORIZON" \
  --egg_port 5557 --egg_horizon "$EGG_HORIZON" \
  --order "$ORDER" --only "$ONLY" \
  --egg_max_steps 1600 --banana_max_steps 700 \
  2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}

# ── 拼视频 ──
if compgen -G "$REC/front_*.png" > /dev/null; then
  "$PY" tools/make_video.py --dir "$REC" --out "$OUT/full_flow" --fps 30 >> "$LOG" 2>&1 \
    && echo "[flow] 视频 $OUT/full_flow.mp4"
fi

echo "[flow] 退出码 $RC，日志 $LOG，结果 $OUT/flow_result.json"
exit $RC
