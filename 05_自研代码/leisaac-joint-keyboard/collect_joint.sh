#!/usr/bin/env bash
# 12 维关节键盘 —— **一条命令采集**（起仿真 → 等桥接 → 调采集驱动 → 收尾 → 打印转换命令）
#
# 为什么不用 `reproduce/collect.sh --no_sim`：
#   那个脚本里有一条无条件检查 `if [[ -e "$DATASET" ]]; then exit 2`，
#   而仿真启动时就已经把 HDF5 建出来了 → 必然被拒绝。
#   这里直接调用 `reproduce/collect_driver.py`（驱动本身没有这个检查）。
#
# 用法（参数风格与官方 collect.sh 一致）：
#   bash custom_joint/collect_joint.sh --episodes 15 --episode_time 60 \
#        --dataset datasets/sf_joint_v1.hdf5 --start_x 2.70 --start_y 1.05 --start_yaw 3.1416
#
#   bash custom_joint/collect_joint.sh --help
set -euo pipefail

CUSTOM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$CUSTOM_DIR/.." && pwd)"
# shellcheck source=/dev/null
source "$REPO/reproduce/leisaac_env.sh"

# ── 默认值 ────────────────────────────────────────────────────────────────────
EPISODES=15
EPISODE_TIME=60
RESET_TIME=15
STAMP="$(date +%m%d_%H%M)"
DATASET="datasets/sf_joint_${STAMP}.hdf5"
TASK="LeIsaac-SmartFactory-v0"
TASK_DESC="把香蕉放进收纳盒"
BRIDGE_PORT=5560
START_ARGS=(--start_at shelf)
KEEP_SIM=0
NO_CAMERAS=0
SKIP_PORT_CHECK=0

usage() {
    sed -n '2,16p' "$0"
    cat <<'EOF'

参数：
  --episodes N          录几条（默认 15）
  --episode_time S      每条多少秒（默认 60）
  --reset_time S        条间停多少秒（默认 15）
  --dataset PATH        输出 HDF5（默认 datasets/sf_joint_<月日_时分>.hdf5；必须不存在）
  --task_desc TEXT      任务描述（转换/训练用，默认"把香蕉放进收纳盒"）
  --start_at ZONE       作业位：shelf / transfer / home / park（默认 shelf）
  --start_x / --start_y / --start_yaw
                        自定义起点（给任一即覆盖 --start_at 的对应分量）
  --task NAME           任务名（默认 LeIsaac-SmartFactory-v0）
  --port N              桥接端口（默认 5560）
  --no_cameras          不启用相机（**不推荐**：训练/推理都要图像）
  --keep_sim            采集结束后不关仿真（调试用）
  --force               跳过"端口被占用"检查
  -h, --help            显示本帮助

示例：
  # 香蕉（右臂够得着）
  bash custom_joint/collect_joint.sh --episodes 15 --episode_time 60 \
       --start_x 2.70 --start_y 1.05 --start_yaw 3.1416

  # 茄子（左臂够得着）
  bash custom_joint/collect_joint.sh --episodes 15 --episode_time 60 \
       --start_x 2.70 --start_y 0.68 --start_yaw 3.1416
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --episodes)      EPISODES="$2"; shift 2 ;;
        --episode_time)  EPISODE_TIME="$2"; shift 2 ;;
        --reset_time)    RESET_TIME="$2"; shift 2 ;;
        --dataset)       DATASET="$2"; shift 2 ;;
        --task_desc)     TASK_DESC="$2"; shift 2 ;;
        --start_at)      START_ARGS=(--start_at "$2"); shift 2 ;;
        --start_x)       START_ARGS+=(--start_x "$2"); shift 2 ;;
        --start_y)       START_ARGS+=(--start_y "$2"); shift 2 ;;
        --start_yaw)     START_ARGS+=(--start_yaw "$2"); shift 2 ;;
        --task)          TASK="$2"; shift 2 ;;
        --port)          BRIDGE_PORT="$2"; shift 2 ;;
        --no_cameras)    NO_CAMERAS=1; shift ;;
        --keep_sim)      KEEP_SIM=1; shift ;;
        --force)         SKIP_PORT_CHECK=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               echo "[joint-collect] 未知参数: $1" >&2; usage; exit 2 ;;
    esac
done

cd "$REPO"
mkdir -p "$(dirname "$DATASET")" reproduce/out
ABS_DATASET="$(cd "$(dirname "$DATASET")" && pwd)/$(basename "$DATASET")"
SIM_LOG="$REPO/reproduce/out/collect_sim_joint.log"

echo "════════════════════════════════════════════════════════════════"
echo "  关节键盘数采（12 维关节动作，可走 ACT 推理）"
echo "    任务      : $TASK"
echo "    数据集    : $DATASET"
echo "    条数/时长 : $EPISODES 条 × ${EPISODE_TIME}s（条间停 ${RESET_TIME}s）"
echo "    起点      : ${START_ARGS[*]}"
echo "    相机      : $( [[ $NO_CAMERAS == 1 ]] && echo '关（不推荐）' || echo '开' )"
echo "    仿真日志  : $SIM_LOG"
echo "════════════════════════════════════════════════════════════════"

# ── 前置检查 ──────────────────────────────────────────────────────────────────
if [[ -e "$ABS_DATASET" ]]; then
    echo "[joint-collect] [ERROR] 数据集已存在：$ABS_DATASET" >&2
    echo "               换个名字，或删掉旧文件（录制会拒绝覆盖）" >&2
    exit 2
fi

port_up() {
    python3 - "$BRIDGE_PORT" <<'PY' 2>/dev/null
import socket, sys
s = socket.socket(); s.settimeout(0.3)
sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
}

if port_up; then
    if [[ $SKIP_PORT_CHECK == 1 ]]; then
        echo "[joint-collect] ⚠ 端口 $BRIDGE_PORT 已被占用，但 --force 指定继续（可能连到旧仿真！）"
    else
        echo "[joint-collect] [ERROR] 端口 $BRIDGE_PORT 已有服务在监听 —— 可能还有旧仿真在跑" >&2
        echo "               先关掉它（pkill -f run_joint_teleop），或加 --force" >&2
        exit 2
    fi
fi

# ── 启动关节仿真（独立进程组，方便整组收掉）──────────────────────────────────
SIM_ARGS=(
    --task "$TASK"
    --bridge_port "$BRIDGE_PORT"
    --record
    --dataset_file "$ABS_DATASET"
    "${START_ARGS[@]}"
)
[[ $NO_CAMERAS == 1 ]] || SIM_ARGS+=(--enable_cameras)

echo "[joint-collect] 启动仿真…"
export JOINT_KEYBOARD_AUTO_START=1   # 免按 B：仿真一起来就接管手臂，录制完全交给驱动
setsid bash "$CUSTOM_DIR/ros2_chassis_teleop_joint.sh" "${SIM_ARGS[@]}" >"$SIM_LOG" 2>&1 &
SIM_PID=$!
SIM_OWNED=1

cleanup() {
    if [[ $SIM_OWNED == 1 ]]; then
        kill -TERM -"$SIM_PID" 2>/dev/null || true
        sleep 3
        kill -KILL -"$SIM_PID" 2>/dev/null || true
    fi
}
trap 'echo; echo "[joint-collect] 收到中断，正在收尾…"; cleanup; exit 130' INT TERM

echo "[joint-collect] 等待仿真就绪（桥接 :$BRIDGE_PORT，最多 240s）…"
READY=0
for i in $(seq 1 240); do
    if ! kill -0 "$SIM_PID" 2>/dev/null; then
        echo "[joint-collect] [ERROR] 仿真进程已退出，看日志：$SIM_LOG" >&2
        tail -n 25 "$SIM_LOG" >&2 || true
        exit 3
    fi
    if port_up; then READY=1; break; fi
    sleep 1
    if (( i % 20 == 0 )); then echo "[joint-collect]   …已等 ${i}s"; fi
done
if [[ $READY != 1 ]]; then
    echo "[joint-collect] [ERROR] 等待超时，仿真没有起来：$SIM_LOG" >&2
    tail -n 25 "$SIM_LOG" >&2 || true
    cleanup
    exit 3
fi
echo "[joint-collect] ✅ 仿真就绪，开始采集"

# ── 采集驱动（直接调 driver，绕开 collect.sh 的"文件已存在"检查）──────────────
set +e
python3 "$REPO/reproduce/collect_driver.py" \
    --episodes "$EPISODES" \
    --episode_time "$EPISODE_TIME" \
    --reset_time "$RESET_TIME" \
    --host 127.0.0.1 \
    --port "$BRIDGE_PORT" \
    --shutdown
DRIVER_RC=$?
set -e

# 驱动结束时会发 shutdown=True，仿真应自行优雅退出（刷盘）
echo "[joint-collect] 等待仿真优雅退出（最多 45s）…"
for _ in $(seq 1 45); do
    kill -0 "$SIM_PID" 2>/dev/null || break
    sleep 1
done
if kill -0 "$SIM_PID" 2>/dev/null; then
    if [[ $KEEP_SIM == 1 ]]; then
        echo "[joint-collect] --keep_sim：仿真保留在运行"
        SIM_OWNED=0
    else
        echo "[joint-collect] 仿真未自行退出，强制收尾"
        cleanup
    fi
fi
trap - INT TERM

# ── 收尾报告 ──────────────────────────────────────────────────────────────────
echo
echo "════════════════════════════════════════════════════════════════"
if [[ -e "$ABS_DATASET" ]]; then
    SIZE=$(du -h "$ABS_DATASET" | cut -f1)
    PYBIN="${LEISAAC_LR_PY:-$HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python}"
    [[ -x "$PYBIN" ]] || PYBIN="python3"
    STATS=$("$PYBIN" - "$ABS_DATASET" "$EPISODE_TIME" <<'PY' 2>/dev/null || true
import sys
try:
    import h5py
except Exception:
    sys.exit(0)
p, ep = sys.argv[1], float(sys.argv[2])
try:
    f = h5py.File(p, "r", locking=False)
except Exception:
    sys.exit(0)
d = list(f["data"].keys())
ok = [k for k in d if f["data"][k].attrs.get("success", False)]
if ok:
    g = f["data"][ok[-1]]
    n = int(g.attrs.get("num_samples", 0))
    dim = int(g["obs/actions"].shape[1])
    print(f"demos={len(d)} success={len(ok)} action_dim={dim} fps≈{n/ep:.1f}")
else:
    print(f"demos={len(d)} success=0")
f.close()
PY
)
    echo "  ✅ 采集结束  文件: $ABS_DATASET  ($SIZE)"
    echo "     统计: ${STATS:-（无法读取）}"
    REPO_ID="$(basename "$ABS_DATASET" .hdf5)"
    LR="${LEISAAC_LR_PY:-$HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python}"
    cat <<EOF

  下一步：转 LeRobot 数据集
    $LR scripts/convert/hdf5_to_lerobot_v3.py \\
        --hdf5 $ABS_DATASET --repo_id $REPO_ID \\
        --root $REPO/datasets/lerobot \\
        --task "$TASK_DESC" --fps 30 --verify

  （fps 用 30 与官方流程一致；实际录制步频约 14-17 Hz，只影响视频时间戳，不影响帧序）
EOF
else
    echo "  ⚠ 没有找到数据集文件：$ABS_DATASET"
fi
echo "════════════════════════════════════════════════════════════════"
echo "[joint-collect] 驱动返回码: $DRIVER_RC"
exit "$DRIVER_RC"
