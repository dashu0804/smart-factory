#!/usr/bin/env bash
# 一键安装：把「12 维关节键盘」装进现有 LeIsaac 仓库的 custom_joint/ 目录。
#
#   bash install.sh                 # 默认装到 ~/leisaac/custom_joint
#   bash install.sh /path/to/custom_joint
#
# 只复制文件，**不修改**发布包里的任何文件。
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-$HOME/leisaac/custom_joint}"
REPO="$(dirname "$DEST")"

echo "════════════════════════════════════════════════════════════════"
echo "  LeIsaac 12 维关节键盘 —— 安装"
echo "    源目录 : $SRC"
echo "    目标   : $DEST"
echo "    仓库   : $REPO"
echo "════════════════════════════════════════════════════════════════"

# ── 前置检查 ──────────────────────────────────────────────────────────────────
fail() { echo "[install] [ERROR] $*" >&2; exit 1; }

[[ -f "$REPO/scripts/environments/ros2_chassis_teleop.py" ]] \
    || fail "在 $REPO 下找不到 scripts/environments/ros2_chassis_teleop.py —— 请确认 LeIsaac 仓库路径"
[[ -f "$REPO/reproduce/collect_driver.py" ]] \
    || fail "在 $REPO 下找不到 reproduce/collect_driver.py"

# Isaac Sim 路径（从仓库的 local.env / 环境变量推断）
ISAACSIM_DIR="${ISAACSIM_DIR:-$HOME/isaac-sim-6.0.1}"
if [[ -f "$REPO/reproduce/local.env" ]]; then
    # shellcheck disable=SC1091
    source "$REPO/reproduce/local.env" || true
    ISAACSIM_DIR="${ISAACSIM_DIR:-$HOME/isaac-sim-6.0.1}"
fi
[[ -x "$ISAACSIM_DIR/python.sh" ]] \
    || echo "[install] ⚠ 没找到 Isaac Sim 的 python.sh（$ISAACSIM_DIR）—— 运行时会失败，请先确认安装"

PYBIN="${LEISAAC_LR_PY:-$HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python}"
[[ -x "$PYBIN" ]] || echo "[install] ⚠ 没找到 lerobot 的 python（$PYBIN）—— 只影响采集后的转换/训练"

# ── 复制 ──────────────────────────────────────────────────────────────────────
mkdir -p "$DEST"
for f in bi_joint_keyboard.py joint_patch.py run_joint_teleop.py \
         ros2_chassis_teleop_joint.sh collect_joint.sh README.md SHA256SUMS; do
    [[ -f "$SRC/$f" ]] || fail "安装包缺少文件: $f"
    cp -f "$SRC/$f" "$DEST/$f"
done
chmod 644 "$DEST"/*.py "$DEST/README.md" "$DEST/SHA256SUMS"
chmod 755 "$DEST"/*.sh

# ── 语法自检 ──────────────────────────────────────────────────────────────────
for f in bi_joint_keyboard.py joint_patch.py run_joint_teleop.py; do
    python3 -m py_compile "$DEST/$f" || fail "$f 语法检查失败"
done
bash -n "$DEST/ros2_chassis_teleop_joint.sh" || fail "ros2_chassis_teleop_joint.sh 语法检查失败"
bash -n "$DEST/collect_joint.sh"           || fail "collect_joint.sh 语法检查失败"
rm -rf "$DEST/__pycache__" 2>/dev/null || true

echo
echo "✅ 安装完成：$DEST"
echo
echo "下一步："
echo "  1) 先跑一次冒烟（会开窗口，约 2 分钟）:"
echo "     bash $DEST/ros2_chassis_teleop_joint.sh --start_at shelf --enable_cameras --no_record"
echo "     看到 '12 维关节键盘已就绪' 且动作维度=12 即可"
echo
echo "  2) 采集（一条命令，自动起仿真 + 录 + 关）:"
echo "     bash $DEST/collect_joint.sh --episodes 15 --episode_time 60 \\"
echo "          --start_x 2.70 --start_y 1.05 --start_yaw 3.1416"
echo
echo "  卸载：rm -rf $DEST   （发布包本来就没被改，删掉即恢复）"
echo "════════════════════════════════════════════════════════════════"
