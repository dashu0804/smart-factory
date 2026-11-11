#!/usr/bin/env bash
# 安全看护：每 60 s 采样 GPU 温度/显存、内存、磁盘、电池；越界则杀掉训练并写 STOP 标记。
ROOT="${LEISAAC_ROOT:-$HOME/leisaac}"
LOG="$ROOT/logs/safety.log"
STOP="$ROOT/logs/STOP_REASON.txt"
cd "$ROOT" || { echo "找不到项目根 $ROOT，可用 LEISAAC_ROOT 指定" >&2; exit 1; }
: > "$LOG"
BAT=$(upower -e 2>/dev/null | grep -m1 BAT)

while true; do
  TS=$(date '+%F %T')
  GPU=$(nvidia-smi --query-gpu=temperature.gpu,memory.used,utilization.gpu --format=csv,noheader,nounits | head -1)
  TEMP=$(echo "$GPU" | cut -d, -f1 | tr -d ' ')
  GMEM=$(echo "$GPU" | cut -d, -f2 | tr -d ' ')
  UTIL=$(echo "$GPU" | cut -d, -f3 | tr -d ' ')
  AVAIL=$(LC_ALL=C free -m | awk '/^Mem:/{print $7}')
  DISKFREE=$(LC_ALL=C df -m / | awk 'NR==2{print $4}')
  LOAD=$(cut -d' ' -f1 /proc/loadavg)

  BPCT=100; BSTATE=na
  if [ -n "$BAT" ]; then
    BPCT=$(upower -i "$BAT" | awk '/percentage:/{gsub("%","");print $2}')
    BSTATE=$(upower -i "$BAT" | awk '/state:/{print $2}')
  fi

  TEMP=${TEMP:-0}; GMEM=${GMEM:-0}; AVAIL=${AVAIL:-99999}; DISKFREE=${DISKFREE:-99999}; BPCT=${BPCT:-100}
  echo "$TS gpu_temp=${TEMP}C gpu_mem=${GMEM}MiB util=${UTIL}% mem_avail=${AVAIL}MB disk_free=$((DISKFREE/1024))GB load=$LOAD batt=${BPCT}%/$BSTATE" >> "$LOG"

  REASON=""
  if [ "$TEMP" -ge 86 ]; then REASON="GPU 温度 ${TEMP}C ≥ 86C"; fi
  if [ "$GMEM" -ge 7700 ]; then REASON="${REASON} 显存 ${GMEM}MiB 接近上限"; fi
  if [ "$AVAIL" -lt 800 ]; then REASON="${REASON} 可用内存 ${AVAIL}MB < 800MB"; fi
  if [ "$DISKFREE" -lt 8000 ]; then REASON="${REASON} 磁盘剩余 $((DISKFREE/1024))GB < 8GB"; fi
  # 电池低于 15% 还是在放电（没插电）→ 立即停，避免再次断电
  if [ "$BSTATE" = "discharging" ] && [ "$BPCT" -lt 15 ]; then
    REASON="${REASON} 电池 ${BPCT}% 仍在放电（疑似未接电源）"
  fi

  if [ -n "$REASON" ]; then
    echo "$TS [STOP] $REASON" >> "$LOG"
    echo "$TS $REASON" > "$STOP"
    for P in $(pgrep -f "lerobot.scripts.lerobot[_]train"); do kill -TERM "$P" 2>/dev/null; done
    sync
    exit 1
  fi
  sleep 60
done
