#!/usr/bin/env bash
# 单测"回停放区"这一段：起仿真 → 起桥接 → 精确停车到停放区 → 收尾
set +u
ROOT=/home/y7000/leisaac
cd "$ROOT" || exit 1
bash reproduce/stop_all.sh -y > /dev/null 2>&1
bash reproduce/ros2_chassis_teleop.sh --headless --odom_frame world --max_seconds 900 \
  > /tmp/sim_park.log 2>&1 &
SIMPID=$!
for i in $(seq 1 90); do ss -ltnp 2>/dev/null | grep -q ':5560' && break; sleep 2; done
source /opt/ros/humble/setup.bash 2>/dev/null || true
python3 scripts/ros2_leisaac_bridge.py --sim_host 127.0.0.1 --sim_port 5560 \
  > /tmp/bridge_park.log 2>&1 &
BRPID=$!
sleep 6
python3 tools/align_to_pose.py --x 3.55 --y 2.55 --yaw 1.5708 \
  --out_json "$ROOT/logs/park_last.json"
RC=$?
kill -TERM "$BRPID" "$SIMPID" 2>/dev/null
sleep 3
bash reproduce/stop_all.sh -y > /dev/null 2>&1
echo "[park-leg] rc=$RC"
exit $RC
