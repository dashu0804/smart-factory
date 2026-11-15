#!/usr/bin/env bash
# 3.6 验收：三组位姿，各 4 回合（exact / measured / yaw067）
# 用法：bash tools/verify_3_6.sh [checkpoint 步数，默认 020000]
set -u
cd "$(dirname "$0")/.." || exit 1
source reproduce/leisaac_env.sh >/dev/null 2>&1

STEP="${1:-020000}"
CK="outputs/train/sf_banana_act_3.6/checkpoints/$STEP/pretrained_model"
OUT="logs/verify_3.6_summary.log"
: > "$OUT"

echo "== 等待 $CK 出现 ==" | tee -a "$OUT"
for i in $(seq 240); do [ -f "$CK/config.json" ] && break; sleep 15; done
[ -f "$CK/config.json" ] || { echo "❌ checkpoint 不存在" | tee -a "$OUT"; exit 1; }

"$LR_PY" scripts/evaluation/act_action_server.py --checkpoint_path "$CK" --port 5556 \
  > logs/srv_3.6.log 2>&1 &
SRV=$!
for i in $(seq 60); do ss -ltn 2>/dev/null | grep -q ":5556 " && break; sleep 1; done

run_case () {          # $1=标签 $2=x $3=y $4=yaw $5=回合数
  echo "== 位姿组 $1 ($2, $3, $4) ==" | tee -a "$OUT"
  timeout 1500 ~/isaac-sim-6.0.1/python.sh scripts/evaluation/eval_act_smartfactory.py \
    --headless --episodes "$5" --max_steps 700 --horizon 10 --park \
    --start_x "$2" --start_y "$3" --start_yaw "$4" \
    --out "eval_3.6_$1" > "logs/eval_3.6_$1.log" 2>&1
  grep -E "ep[0-9]+ 结束|成功率" "logs/eval_3.6_$1.log" | tail -6 | tee -a "$OUT"
}

run_case exact    2.70 0.95 3.1416 4
run_case measured 2.699094224586702 0.9499889951984516 -3.139608374181254 4
run_case yaw067   2.70 0.95 3.13 4

kill $SRV 2>/dev/null
echo "== 完成 ==" | tee -a "$OUT"
grep -E "成功率" "$OUT" | tee -a "$OUT"
