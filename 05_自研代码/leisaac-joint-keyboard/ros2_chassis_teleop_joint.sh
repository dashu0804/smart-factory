#!/usr/bin/env bash
# 12 维关节键盘遥操 —— 独立启动入口（不修改发布包任何文件）
#
# 用法（与官方入口的参数完全一致，只是默认设备换成 bi-joint-keyboard）：
#   bash ~/leisaac/custom_joint/ros2_chassis_teleop_joint.sh \
#        --start_at shelf --enable_cameras
#
# 显式指定设备：
#   ... --teleop_device bi-joint-keyboard
#
# 想回到原控制模式：直接用原来的入口
#   bash ~/leisaac/reproduce/ros2_chassis_teleop.sh --teleop_device bi-keyboard ...
set -euo pipefail

CUSTOM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$CUSTOM_DIR/.." && pwd)"

# shellcheck source=/dev/null
source "$REPO/reproduce/leisaac_env.sh"
leisaac_require_isaacsim || exit 1

TASK="LeIsaac-SmartFactory-v0"
PORT=5560
DEVICE="bi-joint-keyboard"
EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --task)          TASK="$2"; shift 2 ;;
        --bridge_port)   PORT="$2"; shift 2 ;;
        --teleop_device) DEVICE="$2"; shift 2 ;;
        -h|--help)       sed -n '2,14p' "$0"; exit 0 ;;
        *)               EXTRA+=("$1"); shift ;;
    esac
done

if [ ! -x "$ISAACSIM_DIR/python.sh" ]; then
    echo "[ERROR] 找不到 Isaac Sim: $ISAACSIM_DIR" >&2
    exit 1
fi

export OMNI_KIT_ACCEPT_EULA=YES
export PRIVACY_CONSENT=Y
export DISPLAY="${DISPLAY:-:0}"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL CONDA_EXE VIRTUAL_ENV || true
if [ -f "$REPO/reproduce/compat_libs_isaac6/libxml2.so.2" ]; then
    export LD_LIBRARY_PATH="$REPO/reproduce/compat_libs_isaac6:${LD_LIBRARY_PATH:-}"
fi
export ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION=0

ARGS=(
    "$CUSTOM_DIR/run_joint_teleop.py"
    --task "$TASK"
    --bridge_port "$PORT"
    --teleop_device "$DEVICE"
)
if [[ " ${EXTRA[*]:-} " != *" --headless "* ]]; then
    ARGS+=(--visualizer kit)
fi

echo "[joint] 任务=$TASK  设备=$DEVICE  桥接端口=$PORT"
echo "[joint] 键位：T 切臂 | 1~6 选关节 | W/S 调角度 | Q/E 调步长(×2 / ÷2) | B 开始"
echo "[joint] 动作空间：12 维关节位置（与实体主手一致，可走 ACT 推理）"
exec "$ISAACSIM_DIR/python.sh" -u "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
