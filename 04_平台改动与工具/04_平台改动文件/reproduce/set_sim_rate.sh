#!/usr/bin/env bash
# 一键切换仿真/相机帧率（30 Hz 或 60 Hz），自动同步键盘灵敏度与相机周期。
#
#   bash reproduce/set_sim_rate.sh 30     # 30 Hz：每步 8 ms，最稳（默认）
#   bash reproduce/set_sim_rate.sh 60     # 60 Hz：每步 14 ms，更顺但更吃 GPU
#
# 会做三件事（每次都先备份到 params_backup/rate_<时间戳>/）：
#   1. smart_factory_env_cfg.py：decimation（1 或 2）+ 三路相机 update_period
#   2. 键盘灵敏度按帧率成比例缩放（保证"手感的物理速度"不变）
#   3. 语法检查
#
# ⚠️ 改帧率会改变**动作数值刻度**（每步增量变了），所以：
#   · 训练/推理必须用同一帧率；
#   · 换帧率后要**重新采数据**，并让转换时的 --fps 与之一致（30 或 60）。
set -euo pipefail

RATE="${1:-}"
if [[ "$RATE" != "30" && "$RATE" != "60" ]]; then
    echo "用法: bash reproduce/set_sim_rate.sh 30|60" >&2
    exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

CFG="source/leisaac/leisaac/tasks/smart_factory/smart_factory_env_cfg.py"
KBI="source/leisaac/leisaac/devices/keyboard/bi_so101_keyboard.py"
KBS="source/leisaac/leisaac/devices/keyboard/so101_keyboard.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
BAK="params_backup/rate_${STAMP}"
mkdir -p "$BAK"
cp -a "$CFG" "$KBI" "$KBS" "$BAK"/

python3 - "$RATE" "$CFG" "$KBI" "$KBS" <<'PY'
import pathlib, re, sys

rate = sys.argv[1]
cfg = pathlib.Path(sys.argv[2])
kfiles = [pathlib.Path(p) for p in sys.argv[3:]]

decimation = 2 if rate == "30" else 1
period = "1 / 30.0" if rate == "30" else "1 / 60.0"
pos = "0.01" if rate == "30" else "0.005"
joint = "0.15" if rate == "30" else "0.075"
rot = "0.15" if rate == "30" else "0.075"

s = cfg.read_text()
s = re.sub(r"(width=320, height=240, update_period=)1 / (?:30|60)\.0,", rf"\g<1>{period},", s)
s = re.sub(r"self\.decimation = [12]", f"self.decimation = {decimation}", s)
cfg.write_text(s)

for f in kfiles:
    t = f.read_text()
    t = re.sub(r"self\.pos_sensitivity = [0-9.]+ \* sensitivity", f"self.pos_sensitivity = {pos} * sensitivity", t)
    t = re.sub(r"self\.joint_sensitivity = [0-9.]+ \* sensitivity", f"self.joint_sensitivity = {joint} * sensitivity", t)
    t = re.sub(r"self\.rot_sensitivity = [0-9.]+ \* sensitivity", f"self.rot_sensitivity = {rot} * sensitivity", t)
    f.write_text(t)
print(f"[rate] 已写入 {rate} Hz：decimation={decimation}, camera={period}, pos={pos}, joint={joint}, rot={rot}")
PY

python3 -m py_compile "$CFG" "$KBI" "$KBS"
echo "[rate] 语法 OK；备份在 $BAK"
echo "[rate] 重启仿真生效；录数据后转换请用 --fps $RATE"
