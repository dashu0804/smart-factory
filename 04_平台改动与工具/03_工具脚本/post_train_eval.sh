#!/usr/bin/env bash
# 训完自动评测：起 ACT 服务端 → 等端口就绪 → 跑 N 回合 → 关服务端 → 打印成功率
# 用法: bash tools/post_train_eval.sh <checkpoint_dir> <out_dir> <episodes> [extra eval args...]
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT="$1"; OUT="$2"; EPS="${3:-6}"; shift 3 || true

PORT=5556
# 清理旧服务端（精确匹配，避免杀掉自身）
for P in $(pgrep -f "act_action[_]server"); do kill -TERM "$P" 2>/dev/null; done
sleep 2

"$HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python" scripts/evaluation/act_action_server.py \
  --checkpoint_path "$CKPT/pretrained_model" --port $PORT > logs/act_server_eval.log 2>&1 &
SVPID=$!
for i in $(seq 1 90); do
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then break; fi
  sleep 1
done
if ! ss -ltn 2>/dev/null | grep -q ":$PORT "; then
  echo "[eval] 服务端未就绪，退出"; tail -5 logs/act_server_eval.log; kill -9 $SVPID 2>/dev/null; exit 2
fi
echo "[eval] 服务端就绪 (pid $SVPID, port $PORT)"

run_eval() {
  "$HOME/isaac-sim-6.0.1/python.sh" scripts/evaluation/eval_act_smartfactory.py \
    --headless --episodes "$EPS" --max_steps 700 --horizon ${HORIZON:-10} \
    --start_x 2.70 --start_y 0.95 --start_yaw 3.1416 \
    --save_frames --record_dir "${OUT}_rec" --out "$OUT" "$@" 2>&1 | tee "$OUT.log" | grep -E "首包动作|结束|成功率"
  return "${PIPESTATUS[0]}"
}

run_eval || run_eval
# 若 Kit 偶发崩溃（exit 139）导致没跑完，重跑一次
if ! grep -q "成功率" "$OUT.log" 2>/dev/null; then
  echo "[eval] 首轮未跑完（疑似 Kit 崩溃），重试一次"
  run_eval || true
fi

kill -TERM $SVPID 2>/dev/null; sleep 2; kill -9 $SVPID 2>/dev/null
echo "[eval] 服务端已关闭"
