#!/usr/bin/env bash
# 比赛包自检：确认环境、模型、脚本、端口都就绪。只读检查，不改任何东西。
set -u
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # 定稿根目录（本脚本在 scripts/ 下）
OK=0; BAD=0

chk() {  # chk <说明> <命令...>
  if eval "$2" >/dev/null 2>&1; then printf "  ✓ %s\n" "$1"; OK=$((OK+1));
  else printf "  ✗ %s\n" "$1"; BAD=$((BAD+1)); fi
}

echo "═══ 一、比赛包完整性 ═══"
EGG=~/leisaac/outputs/train/act_eggplant_6_0/checkpoints/040000/pretrained_model
BAN=~/leisaac/outputs/train/sf_banana_act_3.7/checkpoints/030000/pretrained_model
chk "茄子模型 040000（7 个文件）" "[ \$(ls \"$EGG\" 2>/dev/null | wc -l) -eq 7 ]"
chk "茄子模型 sha256 正确" "echo \"b64407a2898f48bca9d5da5988be5983eb7bbf795b5685031ff6851bb6d4b7d0  $EGG/model.safetensors\" | sha256sum -c --quiet -"
chk "香蕉模型 030000（7 个文件）" "[ \$(ls \"$BAN\" 2>/dev/null | wc -l) -eq 7 ]"
chk "香蕉模型 sha256 正确" "echo \"ed246639fe64c1853b5facd41cee851421750fa333823553a1035996665ecf17  $BAN/model.safetensors\" | sha256sum -c --quiet -"
for f in full_flow.py run_full_flow.sh act_action_server.py align_to_pose.py make_video.py check_env.sh; do
  chk "定稿脚本 $f" "[ -f \"$PKG/scripts/$f\" ]"
done

echo "═══ 二、部署是否完成（工作副本） ═══"
for f in full_flow.py run_full_flow.sh make_video.py align_to_pose.py; do
  chk "已部署 ~/leisaac/tools/$f" "[ -f \"$HOME/leisaac/tools/$f\" ]"
done
chk "已部署 ~/leisaac/scripts/evaluation/act_action_server.py" "[ -f \"$HOME/leisaac/scripts/evaluation/act_action_server.py\" ]"
chk "tools/ 与定稿的 full_flow.py 一致" "cmp -s \"$PKG/scripts/full_flow.py\" \"$HOME/leisaac/tools/full_flow.py\""

echo "═══ 三、仿真环境 ═══"
chk "Isaac Sim 6.0.1 存在" "[ -x $HOME/isaac-sim-6.0.1/python.sh ]"
chk "工作副本 ~/leisaac 存在" "[ -d $HOME/leisaac/scripts/evaluation ]"
chk "conda 环境 leisaac-lerobot-sim" "[ -x $HOME/miniconda3/envs/leisaac-lerobot-sim/bin/python ]"

echo "═══ 四、运行资源 ═══"
GPU_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
printf "  · GPU 显存占用：%s MiB（<500 视为干净）\n" "${GPU_MEM:-未知}"
if [ -n "${GPU_MEM:-}" ] && [ "${GPU_MEM:-0}" -gt 1000 ]; then printf "  ✗ GPU 显存 >1000 MiB，可能有残留进程\n"; BAD=$((BAD+1)); fi
DISK=$(df -h "$HOME" | tail -1 | awk '{print $4}')
printf "  · 磁盘可用：%s\n" "$DISK"
for p in 5556 5557 5560; do
  if ss -ltn 2>/dev/null | grep -q ":$p "; then printf "  ⚠ 端口 %s 已被占用\n" "$p"; BAD=$((BAD+1));
  else printf "  ✓ 端口 %s 空闲\n" "$p"; OK=$((OK+1)); fi
done

echo "═══ 五、文件校验 ═══"
if [ -f "$PKG/校验和.txt" ]; then
  if (cd "$PKG" && sha256sum -c --quiet 校验和.txt >/dev/null 2>&1); then
    echo "  ✓ 定稿校验和全部通过"; OK=$((OK+1))
  else
    echo "  ✗ 定稿校验和有失败项（cd $PKG && sha256sum -c 校验和.txt 查看）"; BAD=$((BAD+1))
  fi
else
  echo "  ⚠ 未找到 校验和.txt"
fi

echo
echo "═══ 结果：通过 $OK 项，异常 $BAD 项 ═══"
[ "$BAD" -eq 0 ] && echo "  可以开始比赛流程" || echo "  请先处理上面的异常项"
if [ "$BAD" -eq 0 ]; then exit 0; else exit 1; fi
